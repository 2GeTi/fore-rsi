# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base agent role class managing step-scoped MCP submissions, turn lifecycles, and peer mail."""

import asyncio
import inspect
import json
import re
import sqlite3
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import wraps
from pathlib import Path
from subprocess import CalledProcessError
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NotRequired, TypeVar, overload

import httpx2
from loguru import logger
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined
from websockets.exceptions import WebSocketException

from forersi.agent_runtimes import (
    AgentTool,
    create_agent_runtime,
)
from forersi.agent_runtimes.base_runtime import (
    InboxMessage as RuntimeInboxMessage,
)
from forersi.agent_runtimes.base_runtime import (
    MessageDeliveryMode,
    PromptStartTimeout,
)
from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.ephemeral_subagent import delegate_subagent
from forersi.workflow_runtimes.shared_docs import SharedVisibilityScope
from forersi.workflow_runtimes.turn1_briefing import (
    KickDirective,
    build_agent_compaction_note,
    clear_pending_turn1_briefing,
    consume_pending_turn1_briefing,
    observe_agent_prompt_tokens,
    rotate_agent_conversation,
    should_rotate_conversation,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_active_work import TurnActiveWorkTracker
from forersi.workflow_runtimes.working_register import append_working_register_reminder
from forersi.workflow_runtimes.workspace_provisioning import run_git

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "INVALID_API_KEY_RE",
    "SESSION_AUTH_EXPIRED_RE",
    "TURN_RUNTIME_EXCEPTIONS",
    "AgentKickedTurnError",
    "AgentNonRetryableTurnError",
    "AgentQuotaExhaustedError",
    "AgentState",
    "AgentTransientTurnError",
    "AgentTurnError",
    "BaseAgent",
    "ExpectedToolCalls",
    "InboxMessage",
    "StepToolCalls",
    "TurnActiveWorkTracker",
    "build_step_retry_prompt",
    "classify_turn_error",
    "coalesce_inbox_messages",
    "extract_quota_errors",
    "first_recoverable_fault",
    "list_team_members",
    "send_team_message",
]


class AgentState(StrEnum):
    """Execution states published by workflow agents to `AgentScheduler` and terminal panes."""

    READY = "ready"
    QUEUED = "queued"
    RUNNING = "running"
    SLEEPING = "sleeping"
    PAUSING = "pausing"
    PAUSED = "paused"
    RETIRED = "retired"
    FAILED = "failed"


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

TURN_RUNTIME_EXCEPTIONS = (
    RuntimeError,
    OSError,
    CalledProcessError,
    TimeoutError,
    httpx2.HTTPError,
    WebSocketException,
)

QUOTA_EXHAUSTED_RE = re.compile(
    r"insufficient_quota"
    r"|exceeded your current quota"
    r"|billing_hard_limit"
    r"|credit balance is too low"
    r"|insufficient credits"
    r"|out of credits"
    r"|out of extra usage"
    r"|usage[_ ]limit[_ ]reached"
    r"|(?:individual|team|account|plan|subscription|billing) quota(?:[_ ]limit)?[_ ](?:reached|exhausted|exceeded)"
    r"|upgrade your (?:subscription|plan)"
    r"|(?:you(?:'ve|\u2019ve| have) )?hit your (?:usage )?limit"
    r"|exhausted your capacity"
    r"|(?:daily|weekly|monthly) (?:spend |usage )?limit"
    r"|payment required"
    r"|\b(?:http|status)[_ =:]*402\b",
    re.IGNORECASE,
)

GENERIC_QUOTA_EXCEEDED_RE = re.compile(
    r"\bquota(?:[_ ]limit)?[_ ](?:exceeded|reached|exhausted)\b"
    r"|resource[_ ]exhausted[^\n]{0,120}\bquota\b",
    re.IGNORECASE,
)

BURST_RATE_LIMIT_RE = re.compile(
    r"per[_ ](?:min(?:ute)?|sec(?:ond)?)\b"
    r"|(?:requests?|reqs?|tokens?)\s*(?:per|/)\s*(?:min(?:ute)?|sec(?:ond)?|m|s)\b"
    r"|(?<![.\w/-])(?:rpm|tpm|rps|tps)\b",
    re.IGNORECASE,
)

INVALID_API_KEY_RE = re.compile(
    r"invalid[_ ]api[_ ]key"
    r"|api[_ ]key[_ ](?:not[_ ]valid|invalid)",
    re.IGNORECASE,
)

SESSION_AUTH_EXPIRED_RE = re.compile(
    r"authentication[_ ](?:error|failed(?:\s+or\s+timed\s+out)?|required|unavailable)"
    r"|\bauth\s+timed\s+out\b"
    r"|token[_ ]expired"
    r"|not logged in(?:to)?"
    r"|\b(?:unauthorized|unauthenticated)\b"
    r"|\b(?:http|status)[_ =:]*401\b"
    r"|re-authenticate"
    r"|please sign in"
    r"|sign in again",
    re.IGNORECASE,
)

UPSTREAM_TRANSIENT_RE = re.compile(
    r"(?<![.\w/:-])(?:408|429|500|502|503|504|529)(?![.\w/-])"
    r"|rate[_ ]limit"
    r"|too many requests"
    r"|\b(?:overloaded|resource[_ ]exhausted|service unavailable|bad gateway|gateway timeout|deadline[_ ]exceeded)\b"
    r"|requested entity was not found"
    r"|\bnot_found\s*\(code\s*404\)",
    re.IGNORECASE,
)

INVALID_MODEL_RE = re.compile(
    r"\bmodel[_ ]not[_ ]found\b"
    r"|not_found_error:\s*model:"
    r"|\bmodels/[^\s'\"]+ is not found\b"
    r"|\bmodel\s+['\"]?[^\s'\"]+['\"]?\s+(?:does not exist|is not found|not found)\b"
    r"|\b(?:unknown|unrecognized)\s+model\b"
    r"|not recognized as a known model"
    r"|do not have access to (?:the )?model\b",
    re.IGNORECASE,
)

CONTEXT_OVERFLOW_RE = re.compile(
    r"context[_ ]length[_ ]exceeded"
    r"|maximum context length"
    r"|prompt is too long"
    r"|request too large"
    r"|input(?: is)? too long"
    r"|context window[^\n]{0,60}(?:exceeded|full|limit)"
    r"|turn ended: (?:MAX_TOKENS|MAX_TOKEN_BUDGET_EXCEEDED)\b",
    re.IGNORECASE,
)

NON_RETRYABLE_TURN_RE = re.compile(
    r"turn ended: USER_CANCELED"
    r"|paused on an interactive tool confirmation"
    r"|\binput_required\b"
    r"|turn ended: (?:SAFETY|RECITATION|TERMINAL_CUSTOM_HOOK)\b"
    r"|\b(?:thread|conversation|trajectory|session)\s+(?:id\s+)?['\"]?[0-9a-f-]{8,}['\"]?\s+not found\b"
    r"|no conversation found with session id",
    re.IGNORECASE,
)

TRANSIENT_CONTINUATION_PROMPT = (
    "Your previous turn was interrupted by a transient API or connection error. "
    "Inspect any processes, files, or tool state already created in this turn so nothing is duplicated, "
    "then complete the required tool submission for the instructions above."
)


class AgentTurnError(RuntimeError):
    """Base exception raised when an agent turn fails due to runtime, network, or quota errors."""


class AgentTransientTurnError(AgentTurnError):
    """Raised when transient network, stream, or rate-limit errors exhaust turn recovery attempts."""


class AgentContextOverflowError(AgentTurnError):
    """Raised when a native turn overflows its context window and requires conversation rotation."""


class AgentNonRetryableTurnError(AgentTurnError):
    """Raised immediately when a turn aborts due to operator cancellation, confirmation, or invalid IDs."""


class AgentQuotaExhaustedError(AgentTurnError):
    """Raised immediately (without blind retries) when model quota, credits, or auth are exhausted."""

    def __init__(self, message: str, *, agent: "BaseAgent | None" = None) -> None:
        """Record `message` and the exhausted `agent` instance for role-slot failover."""
        super().__init__(message)
        self.agent = agent


class AgentKickedTurnError(AgentTurnError):
    """Raised out-of-band when a supervisor aborts a poisoned turn via `kick_and_respawn`."""

    def __init__(
        self,
        directive: KickDirective,
        *,
        agent: "BaseAgent | None" = None,
    ) -> None:
        """Record `directive` and `agent` so the owning subflow immediately respawns Turn 1."""
        label = agent.get_full_name() if agent is not None else "agent"
        super().__init__(f"{label} turn kicked and respawned: {directive.reason}")
        self.directive = directive
        self.agent = agent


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


class BaseAgent:
    """Base class for workflow agent roles backed by a native CLI runtime (`AgentRuntime`).

    Subclasses set `role_name`, declare typed step schemas in `step_models` (consumed via `ask()`)
    or bind multi-call MCP tools with `register_agent_tool`, assign `self.system_prompt` in
    `__init__`, and drive turns natively through `AgentRuntime`.
    """

    role_name: ClassVar[str]
    operator_chat_owned: ClassVar[bool] = False
    step_models: ClassVar[tuple[type[BaseModel], ...]] = ()
    TURN_WAIT_LOG_INTERVAL_SECONDS: ClassVar[float] = 300.0
    INFLIGHT_USAGE_REFRESH_SECONDS: ClassVar[float] = 2.0
    TRANSIENT_TURN_RETRY_LIMIT: ClassVar[int] = 4
    CONTEXT_OVERFLOW_RECOVERY_LIMIT: ClassVar[int] = 2
    MAX_TRANSIENT_BACKOFF_SECONDS: ClassVar[float] = 45.0
    MAX_INBOX_MESSAGES: ClassVar[int] = 16
    MAX_DRAINED_INBOX_BYTES: ClassVar[int] = 8192
    MAX_REANCHOR_NOTE_BYTES: ClassVar[int] = 1024

    def __init__(
        self,
        agent_name: str,
        workgroup: "Workgroup",
        agent_config: AgentConfig,
        *,
        workflow: "BaseWorkflow",
        tools: Sequence[AgentTool] = (),
        step_models: Sequence[type[BaseModel]] = (),
    ) -> None:
        """Construct the agent and register its observed role MCP tools."""
        self.agent_name = agent_name
        self.workgroup = workgroup
        self.base_workflow = workflow
        self.agent_scheduler = workflow.agent_scheduler
        self.workflow_config = workflow.config
        self.system_prompt: str | None = None
        self.model_verified = False
        self.state = AgentState.READY
        self.active_step_name: str | None = None
        self.last_observed_prompt_tokens: int = 0
        self.peak_prompt_tokens: int = 0
        self.observed_compaction_events: int = 0
        self.observed_call_count: int = 0
        self.observed_conversation_key: str = ""
        self.compaction_detected_since_last_step: bool = False
        self.last_dispatched_compaction_reanchor: bool = False
        self.last_dispatched_handoff: bool = False
        self.last_unexpected_tool_error: str | None = None
        self.inbox: list[InboxMessage] = workgroup.pop_saved_inbox(
            agent_name,
            role_prefix=self.role_name.lower(),
        )
        self.last_dispatched_inbox: list[InboxMessage] = []
        self.step_tool_calls: StepToolCalls | None = None
        self.foreground_turn_lock = asyncio.Lock()
        self.preempt_lock = asyncio.Lock()
        self.turn_attempt_generation: int = 0
        self.pending_kick: tuple[int, KickDirective] | None = None
        self.registered_step_models: dict[type[BaseModel], str] = {}
        self.active_step_validators: dict[type[BaseModel], StepModelValidator[Any]] = {}
        self.active_step_result: BaseModel | None = None
        self.active_turn_work: TurnActiveWorkTracker | None = None
        self.temporary_bound_node_ids: tuple[str, ...] = ()
        self.accumulated_turn_seconds: float = 0.0
        self.subagent_condition = asyncio.Condition()
        self.active_ephemeral_subagents = 0
        bound_tools = list(tools)
        for model_cls in dict.fromkeys((*self.step_models, *step_models)):
            t_name = step_model_tool_name(model_cls)
            self.registered_step_models[model_cls] = t_name
            if not any(existing.__name__ == t_name for existing in bound_tools):
                bound_tools.append(build_step_submission_tool(self, model_cls))
        if not any(tool.__name__ == list_team_members.__name__ for tool in bound_tools):
            bound_tools.append(register_agent_tool(list_team_members, caller=self))
        if not any(tool.__name__ == send_team_message.__name__ for tool in bound_tools):
            bound_tools.append(register_agent_tool(send_team_message, caller=self))
        if not any(tool.__name__ == delegate_subagent.__name__ for tool in bound_tools):
            bound_tools.append(register_agent_tool(delegate_subagent, caller=self))
        self.core_tools: tuple[AgentTool, ...] = tuple(bound_tools)
        self.core_observed_tools: tuple[AgentTool, ...] = tuple(
            self.observe_tool_submission(tool) for tool in self.core_tools
        )
        self.extra_tool_names: frozenset[str] = frozenset()
        self.extra_tool_fingerprints: tuple[tuple[str, str, str], ...] = ()
        self.pending_tool_refresh = False
        self.agent_runtime = create_agent_runtime(
            agent_config,
            workflow_directory=workflow.session_directory,
            workgroup_name=workgroup.workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=workflow.tool_mcp_host,
            tools=self.core_observed_tools,
            extra_directories=self.extra_accessible_directories(),
        )
        self.agent_runtime.operator_chat_owned = self.operator_chat_owned
        self.agent_runtime.bind_terminal_scope(
            terminal_session_name=workflow.terminal_session_name,
            inner_session_name=workflow.subworkflow_pane_prefix,
        )
        self.sync_extra_role_tools(workflow.extra_role_tools(self), initial=True)
        self.agent_runtime.on_model_selection_changed = workflow.publish_agent_states
        self.agent_runtime.on_auth_required_changed = lambda required: (
            workflow.set_harness_auth_required(self.agent_runtime.harness_name, required)
        )
        self.on_entry_activated: Callable[[], None] | None = None
        self.agent_runtime.on_entry_pane_activated = self.promote_paused_entry_state
        self.agent_runtime.ephemeral_subagent_count = lambda: self.active_ephemeral_subagents

    def sync_extra_role_tools(
        self,
        extra_tools: Sequence[AgentTool],
        *,
        initial: bool = False,
    ) -> bool:
        """Install or hot-replace workflow `extra_role_tools` on this member's `MCPServer`."""
        core_names = {tool.__name__ for tool in self.core_tools}
        selected: dict[str, AgentTool] = {}
        for tool in extra_tools:
            if not callable(tool):
                continue
            name = getattr(tool, "__name__", "")
            if not name or name in core_names:
                logger.warning(
                    "Skipping extra role tool {!r} on {} (empty or shadows core role tool).",
                    name,
                    self.get_full_name(),
                )
                continue
            selected[name] = tool

        fingerprints = tuple(
            (
                name,
                str(inspect.signature(tool)),
                inspect.getdoc(tool) or "",
            )
            for name, tool in selected.items()
        )
        from mcp.server.mcpserver.exceptions import ToolError

        server = self.agent_runtime.tool_mcp
        for prior_name in self.extra_tool_names:
            with suppress(ToolError, KeyError, ValueError):
                server.remove_tool(prior_name)
        extra_observed: list[AgentTool] = []
        for tool in selected.values():
            observed = self.observe_tool_submission(tool)
            server.add_tool(observed, structured_output=True)
            extra_observed.append(observed)

        self.extra_tool_names = frozenset(selected)
        self.agent_runtime.tools = (*self.core_observed_tools, *extra_observed)
        changed = fingerprints != self.extra_tool_fingerprints
        self.extra_tool_fingerprints = fingerprints
        if not initial and changed:
            if not self.agent_runtime.dormant and not self.agent_runtime.is_entry_pane:
                self.pending_tool_refresh = True
            self.agent_runtime.refresh_agent_config()
            return True
        return False

    def extra_accessible_directories(self) -> tuple[Path, ...]:
        """Return additional host directories this role may read/write outside `session_directory`."""
        return self.base_workflow.workflow_accessible_directories()

    def sync_accessible_directories(self) -> None:
        """Refresh `self.agent_runtime` accessible directory roots when target workspaces change."""
        self.agent_runtime.set_extra_directories(self.extra_accessible_directories())

    def update_system_prompt(self, system_prompt: str) -> None:
        """Update `self.system_prompt` and refresh on-disk/runtime instructions for future turns."""
        self.system_prompt = system_prompt
        self.agent_runtime.system_prompt_text = system_prompt
        self.agent_runtime.refresh_agent_config()

    def active_subagent_count(self) -> int:
        """Return total live ephemeral + native CLI subagents running under this member."""
        return self.active_ephemeral_subagents + self.agent_runtime.native_active_subagents()

    def effective_max_subagents(self) -> int:
        """Return this member's configured `max_subagents` ceiling (default `DEFAULT_MAX_SUBAGENTS`)."""
        limit = self.agent_runtime.agent_config.max_subagents
        return limit if limit is not None else AgentConfig.DEFAULT_MAX_SUBAGENTS

    @asynccontextmanager
    async def acquire_subagent_slot(self) -> AsyncGenerator[None]:
        """Enforce `max_subagents` dynamically across concurrent `delegate_subagent` calls."""
        async with self.subagent_condition:
            while True:
                limit = self.agent_runtime.agent_config.max_subagents
                if limit is not None and limit <= 0:
                    from mcp.server.mcpserver.exceptions import ToolError

                    raise ToolError(
                        f"Subagents are disabled for {self.get_full_name()} (max_subagents=0)."
                    )
                effective_limit = self.effective_max_subagents()
                if (
                    self.active_ephemeral_subagents + self.agent_runtime.native_active_subagents()
                ) < effective_limit:
                    self.active_ephemeral_subagents += 1
                    break
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.subagent_condition.wait(), timeout=0.5)
        self.base_workflow.publish_agent_states()
        try:
            yield
        finally:
            async with self.subagent_condition:
                self.active_ephemeral_subagents = max(0, self.active_ephemeral_subagents - 1)
                self.subagent_condition.notify_all()
            self.base_workflow.publish_agent_states()

    # ------------------------------------------------------------------
    # Core workflow turn execution and step-tool submission loop
    # ------------------------------------------------------------------

    @overload
    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        allow_incomplete: Literal[False] = False,
    ) -> StepModelT:
        """Overload returning a non-optional `StepModelT` when `allow_incomplete` is `False`."""

    @overload
    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        allow_incomplete: Literal[True],
    ) -> StepModelT | None:
        """Overload returning `StepModelT | None` when `allow_incomplete` is `True`."""

    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        allow_incomplete: bool = False,
    ) -> StepModelT | None:
        """Request and return a validated `response_model` instance submitted through its MCP tool."""
        tool_name = self.registered_step_models.get(response_model)
        if tool_name is None:
            raise ValueError(
                f"Declare `{response_model.__name__}` in `{type(self).__name__}.step_models` before calling `ask()`."
            )
        expected = ExpectedToolCalls(
            step=step or tool_name,
            tools=frozenset({tool_name}),
        )
        self.active_step_result = None
        if validate is not None:
            self.active_step_validators[response_model] = validate
        try:
            submitted = await self.request_submission(
                prompt,
                expected,
                max_attempts=max_attempts,
                retry_prompt=retry_prompt,
            )
            result = self.active_step_result
            if submitted and isinstance(result, response_model):
                return result
            if allow_incomplete:
                return None
            raise RuntimeError(f"{self.agent_name} failed to complete `{tool_name}`.")
        finally:
            self.active_step_validators.pop(response_model, None)
            self.active_step_result = None

    async def request_submission(
        self,
        prompt: str,
        expected: ExpectedToolCalls,
        *,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        is_step_complete: Callable[[], bool] | None = None,
    ) -> bool:
        """Dispatch `prompt` and wait until `expected` MCP tool calls succeed or attempts run out.

        Called by role methods (`propose_direction`, `explore_item`, `run_experiments`, etc.).
        Pass `retry_prompt` when a missing report must be collected without repeating side effects.

        Step submission & fault-recovery loop:
            attempt = 1 .. min(workflow.max_attempts, max_attempts)
                --> send_message(prompt, expected_tool_calls=expected) --> wait_for_settle()
                    +-- quota / auth exhausted     --> mark `FAILED`, raise `AgentQuotaExhaustedError`
                    +-- transient network / stream --> if tool already submitted, accept immediately;
                    |                                  else mark step `interrupted` (preserving `attempt_number`),
                    |                                  backoff + `reconnect()` up to `TRANSIENT_TURN_RETRY_LIMIT`
                    +-- settled normally           --> check `tool_submission_status()`
                        +-- "submitted"            --> return True
                        +-- "not_submitted"        --> switch to `retry_prompt` (if given) --> next attempt
                        +-- "exceed_limit_try"     --> return False
        """
        limit = self.workflow_config.max_attempts
        if max_attempts is not None:
            limit = min(limit, max_attempts)
        if limit <= 0:
            return False

        async with self.foreground_turn_lock:
            return await self.execute_locked_submission(
                prompt,
                expected,
                limit=limit,
                retry_prompt=retry_prompt,
                is_step_complete=is_step_complete,
            )

    async def execute_locked_submission(
        self,
        prompt: str,
        expected: ExpectedToolCalls,
        *,
        limit: int,
        retry_prompt: str | None = None,
        is_step_complete: Callable[[], bool] | None = None,
    ) -> bool:
        """Run one serialized `request_submission` attempt loop while holding `foreground_turn_lock`."""
        if self.step_tool_calls is not None and self.step_tool_calls.outcome is not None:
            self.step_tool_calls = None

        started = time.monotonic()
        active_prompt = prompt
        settled_prompt_after_turn = prompt
        prompt_accepted = False
        transient_failures = 0
        sent_this_attempt = False
        overflow_recoveries = 0
        dispatched_inbox_for_overflow: list[InboxMessage] = []
        status: ToolSubmissionStatus = "not_submitted"
        self.active_step_name = expected.step
        self.turn_attempt_generation += 1
        active_generation = self.turn_attempt_generation
        self.base_workflow.publish_agent_states()
        try:
            with self.track_step_active_work():
                turn_started_epoch = time.time()
                turn_profile: str | None = None
                while status == "not_submitted":
                    attempt_started = time.monotonic()
                    try:
                        (
                            sent_this_attempt,
                            turn_started_epoch,
                            turn_profile,
                        ) = await self.run_single_turn_attempt(
                            active_prompt,
                            active_generation=active_generation,
                            sent_this_attempt=sent_this_attempt,
                            turn_started_epoch=turn_started_epoch,
                            turn_profile=turn_profile,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                            expected_tool_calls=expected,
                            completion_check=is_step_complete,
                        )
                        prompt_accepted = True
                    except AgentKickedTurnError:
                        if self.state == AgentState.RUNNING:
                            await self.set_state(self.idle_state)
                        raise
                    except TURN_RUNTIME_EXCEPTIONS as error:
                        await self.raise_if_turn_kicked(active_generation, cause=error)
                        (
                            already_completed,
                            transient_failures,
                            overflow_recoveries,
                            sent_this_attempt,
                            prompt_accepted,
                            active_prompt,
                            settled_prompt_after_turn,
                        ) = await self.handle_submission_turn_error(
                            error,
                            initial_prompt=prompt,
                            active_prompt=active_prompt,
                            settled_prompt_after_turn=settled_prompt_after_turn,
                            expected=expected,
                            is_step_complete=is_step_complete,
                            sent_this_attempt=sent_this_attempt,
                            prompt_accepted=prompt_accepted,
                            transient_failures=transient_failures,
                            overflow_recoveries=overflow_recoveries,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                        )
                        if already_completed:
                            return True
                        continue

                    transient_failures = 0
                    sent_this_attempt = False
                    status = self.tool_submission_status(max_attempts=limit)
                    self.log_step_attempt(
                        expected,
                        status=status,
                        limit=limit,
                        attempt_elapsed=time.monotonic() - attempt_started,
                        total_elapsed=time.monotonic() - started,
                    )
                    if status == "not_submitted":
                        # Never re-send the full initial `prompt` into a conversation that already settled it.
                        next_prompt = (
                            retry_prompt
                            if retry_prompt is not None
                            else build_step_retry_prompt(expected, self.step_tool_calls)
                        )
                        settled_prompt_after_turn = next_prompt
                        prompt_accepted = False
                        active_prompt = next_prompt
                return status == "submitted"
        finally:
            self.finalize_foreground_turn(expected.step, active_generation, expected=expected)

    async def handle_submission_turn_error(
        self,
        error: BaseException,
        *,
        initial_prompt: str,
        active_prompt: str,
        settled_prompt_after_turn: str,
        expected: ExpectedToolCalls,
        is_step_complete: Callable[[], bool] | None,
        sent_this_attempt: bool,
        prompt_accepted: bool,
        transient_failures: int,
        overflow_recoveries: int,
        dispatched_inbox_for_overflow: list[InboxMessage],
    ) -> tuple[bool, int, int, bool, bool, str, str]:
        """Recover from a runtime error during `execute_locked_submission` and return next loop state."""
        calls = self.step_tool_calls
        if (
            sent_this_attempt
            and calls is not None
            and calls.outcome is None
            and calls.expected is expected
            and (calls.is_step_complete() or (is_step_complete is not None and is_step_complete()))
        ):
            calls.outcome = "submitted"
            self.model_verified = True
            if self.last_dispatched_handoff:
                clear_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                )
                self.last_dispatched_handoff = False
            target_idle = self.idle_state
            if not self.base_workflow.shutting_down and (
                self.agent_runtime.has_pending_prompt or not await self.agent_runtime.is_healthy()
            ):
                with suppress(*TURN_RUNTIME_EXCEPTIONS):
                    if await self.agent_runtime.reconnect(initial_state=target_idle.value):
                        self.state = target_idle
            self.collect_undelivered_messages()
            if self.state == AgentState.RUNNING:
                await self.set_state(target_idle)
            return (
                True,
                transient_failures,
                overflow_recoveries,
                False,
                prompt_accepted,
                active_prompt,
                settled_prompt_after_turn,
            )
        try:
            transient_failures, resume = await self.recover_after_turn_error(
                error,
                attempt=transient_failures + 1,
                limit=self.TRANSIENT_TURN_RETRY_LIMIT,
                step=expected.step,
            )
        except AgentContextOverflowError as overflow_error:
            if (
                sent_this_attempt
                and calls is not None
                and calls.expected is expected
                and calls.outcome is None
            ):
                calls.outcome = "interrupted"
            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
            if await self.try_recover_context_overflow(
                overflow_error,
                recoveries=overflow_recoveries,
                step=expected.step,
            ):
                return (
                    False,
                    0,
                    overflow_recoveries + 1,
                    False,
                    False,
                    initial_prompt,
                    initial_prompt,
                )
            raise
        if sent_this_attempt and resume:
            return (
                False,
                transient_failures,
                overflow_recoveries,
                True,
                prompt_accepted,
                active_prompt,
                settled_prompt_after_turn,
            )
        if (
            sent_this_attempt
            and calls is not None
            and calls.expected is expected
            and calls.outcome is None
        ):
            calls.outcome = "interrupted"
        if sent_this_attempt and self.agent_runtime.last_prompt_accepted:
            prompt_accepted = True
        dispatched_inbox_for_overflow.clear()
        if (
            prompt_accepted
            and active_prompt == settled_prompt_after_turn
            and self.agent_runtime.has_saved_conversation()
        ):
            active_prompt = TRANSIENT_CONTINUATION_PROMPT
        return (
            False,
            transient_failures,
            overflow_recoveries,
            False,
            prompt_accepted,
            active_prompt,
            settled_prompt_after_turn,
        )

    async def run_unstructured_turn(self, prompt: str, *, step: str = "study") -> None:
        """Execute an unstructured turn without required tool submissions (such as `study_framework`)."""
        async with self.foreground_turn_lock:
            await self.execute_locked_unstructured_turn(prompt, step=step)

    async def execute_locked_unstructured_turn(self, prompt: str, *, step: str = "study") -> None:
        """Run one serialized unstructured turn while holding `foreground_turn_lock`."""
        active_prompt = prompt
        prompt_accepted = False
        transient_failures = 0
        sent_this_attempt = False
        overflow_recoveries = 0
        dispatched_inbox_for_overflow: list[InboxMessage] = []
        self.active_step_name = step
        self.turn_attempt_generation += 1
        active_generation = self.turn_attempt_generation
        self.base_workflow.publish_agent_states()
        try:
            with self.track_step_active_work():
                turn_started_epoch = time.time()
                turn_profile: str | None = None
                while True:
                    try:
                        (
                            sent_this_attempt,
                            turn_started_epoch,
                            turn_profile,
                        ) = await self.run_single_turn_attempt(
                            active_prompt,
                            active_generation=active_generation,
                            sent_this_attempt=sent_this_attempt,
                            turn_started_epoch=turn_started_epoch,
                            turn_profile=turn_profile,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                        )
                        return
                    except AgentKickedTurnError:
                        if self.state == AgentState.RUNNING:
                            await self.set_state(self.idle_state)
                        raise
                    except TURN_RUNTIME_EXCEPTIONS as error:
                        await self.raise_if_turn_kicked(active_generation, cause=error)
                        try:
                            transient_failures, resume = await self.recover_after_turn_error(
                                error,
                                attempt=transient_failures + 1,
                                limit=self.TRANSIENT_TURN_RETRY_LIMIT,
                                step=step,
                            )
                        except AgentContextOverflowError as overflow_error:
                            sent_this_attempt = False
                            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
                            if await self.try_recover_context_overflow(
                                overflow_error,
                                recoveries=overflow_recoveries,
                                step=step,
                            ):
                                overflow_recoveries += 1
                                transient_failures = 0
                                prompt_accepted = False
                                active_prompt = prompt
                                continue
                            raise
                        if sent_this_attempt and resume:
                            continue
                        if sent_this_attempt and self.agent_runtime.last_prompt_accepted:
                            prompt_accepted = True
                        dispatched_inbox_for_overflow.clear()
                        sent_this_attempt = False
                        if prompt_accepted and self.agent_runtime.has_saved_conversation():
                            active_prompt = (
                                "Your previous turn was interrupted by a transient API or connection error. "
                                "Inspect any processes or files already modified so nothing is duplicated, "
                                "then continue from your existing context and finish the current step."
                            )
        finally:
            self.finalize_foreground_turn(step, active_generation)

    async def run_single_turn_attempt(
        self,
        active_prompt: str,
        *,
        active_generation: int,
        sent_this_attempt: bool,
        turn_started_epoch: float,
        turn_profile: str | None,
        dispatched_inbox_for_overflow: list[InboxMessage],
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
    ) -> tuple[bool, float, str | None]:
        """Dispatch `active_prompt` (unless resuming a late start), await settle, and mark quota healthy."""
        with self.track_turn_active_work():
            if not sent_this_attempt:
                turn_started_epoch = time.time()
                prior_stamp = self.agent_runtime.launched_profile_stamp
                await self.send_message(
                    active_prompt,
                    expected_tool_calls=expected_tool_calls,
                    completion_check=completion_check,
                )
                dispatched_inbox_for_overflow[:] = self.last_dispatched_inbox
                sent_this_attempt = True
                stamp = self.agent_runtime.launched_profile_stamp
                turn_profile = stamp[0] if stamp is not None else None
                if stamp != prior_stamp:
                    turn_started_epoch = time.time()
            await self.wait_for_settle()
        await self.raise_if_turn_kicked(active_generation)
        dispatched_inbox_for_overflow.clear()
        self.model_verified = True
        self.agent_scheduler.record_turn_quota_healthy(
            self,
            turn_started_at=turn_started_epoch,
            profile_id=turn_profile,
        )
        self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
        return sent_this_attempt, turn_started_epoch, turn_profile

    async def raise_if_turn_kicked(
        self,
        active_generation: int,
        *,
        cause: BaseException | None = None,
    ) -> None:
        """Raise `AgentKickedTurnError` if a mid-turn `kick_and_respawn` targeted `active_generation`."""
        if (kicked := self.consume_pending_kick(active_generation)) is not None:
            if self.state == AgentState.RUNNING:
                await self.set_state(self.idle_state)
            if cause is not None:
                raise AgentKickedTurnError(kicked, agent=self) from cause
            raise AgentKickedTurnError(kicked, agent=self)

    def restore_overflow_inbox(self, dispatched_inbox_for_overflow: list[InboxMessage]) -> None:
        """Re-queue inbox notices consumed by an overflowed turn before rotating the conversation."""
        if dispatched_inbox_for_overflow or self.last_dispatched_inbox:
            self.inbox = coalesce_inbox_messages(
                [*dispatched_inbox_for_overflow, *self.last_dispatched_inbox, *self.inbox],
                max_messages=self.MAX_INBOX_MESSAGES,
            )
            dispatched_inbox_for_overflow.clear()
            self.last_dispatched_inbox.clear()
        self.last_dispatched_compaction_reanchor = False

    def finalize_foreground_turn(
        self,
        step: str,
        active_generation: int,
        *,
        expected: ExpectedToolCalls | None = None,
    ) -> None:
        """Disarm active step tools, flush member turn usage, and clear `active_step_name`."""
        self.consume_pending_kick(active_generation)
        if (
            expected is not None
            and (calls := self.active_step_calls) is not None
            and calls.expected is expected
        ):
            self.step_tool_calls = None
        self.base_workflow.record_member_turn_usage(
            self, node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids
        )
        if self.active_step_name == step:
            self.active_step_name = None
            self.base_workflow.publish_agent_states()

    async def try_recover_context_overflow(
        self,
        overflow_error: AgentContextOverflowError,
        *,
        recoveries: int,
        step: str,
    ) -> bool:
        """Rotate to a fresh conversation on context overflow up to `CONTEXT_OVERFLOW_RECOVERY_LIMIT`."""
        can_rotate = (
            recoveries < self.CONTEXT_OVERFLOW_RECOVERY_LIMIT
            and not self.base_workflow.shutting_down
            and (not self.agent_runtime.operator_chat_owned or self.active_step_name is not None)
            and self.state not in (AgentState.RETIRED, AgentState.FAILED)
        )
        if can_rotate:
            reset_ok = False
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                reset_ok = await self.reset_conversation(allow_operator_chat_reset=True)
            if reset_ok:
                write_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                    kind="overflow",
                    reason="context_overflow",
                    role=self.role_name,
                    planned=False,
                )
                if self.state == AgentState.RUNNING:
                    await self.set_state(AgentState.READY)
                logger.warning(
                    "{agent} hit context window overflow during {step} (rotation {attempt}/{limit}); "
                    "reset conversation and retrying with on-disk handoff: {error}",
                    agent=self.get_full_name(),
                    step=step,
                    attempt=recoveries + 1,
                    limit=self.CONTEXT_OVERFLOW_RECOVERY_LIMIT,
                    error=overflow_error,
                )
                return True
        await self.set_state(AgentState.FAILED)
        return False

    def participates_in_node_active_work(self) -> bool:
        """Return whether turns on this role may bind or block exploration-node active work."""
        return True

    @contextmanager
    def track_cycle_active_work(self) -> Generator[None]:
        """Preserve unbound investigation and companion challenge segments across a multi-step cycle."""
        with self.track_step_active_work():
            yield

    @contextmanager
    def track_step_active_work(self) -> Generator[None]:
        """Open or reuse the active-work scope across validation retries or an enclosing cycle."""
        owns_scope = self.active_turn_work is None
        if owns_scope:
            self.active_turn_work = TurnActiveWorkTracker()
        tracker = self.active_turn_work
        assert tracker is not None
        try:
            yield
        finally:
            if owns_scope:
                unsynced = tracker.drain_unsynced_credits()
                self.active_turn_work = None
                if self.participates_in_node_active_work():
                    self.base_workflow.on_member_step_active_work_finished(
                        self,
                        unsynced_credited_by_node=unsynced,
                    )

    @contextmanager
    def track_turn_active_work(self) -> Generator[None]:
        """Bracket one active native turn attempt (excluding transient backoff sleeps)."""
        created_local = self.active_turn_work is None
        if created_local:
            self.active_turn_work = TurnActiveWorkTracker()
        local_tracker = self.active_turn_work
        assert local_tracker is not None
        self.begin_turn_active_work_attempt()
        try:
            yield
        finally:
            try:
                self.end_turn_active_work_attempt()
            finally:
                if created_local:
                    unsynced = local_tracker.drain_unsynced_credits()
                    self.active_turn_work = None
                    if self.participates_in_node_active_work():
                        self.base_workflow.on_member_step_active_work_finished(
                            self,
                            unsynced_credited_by_node=unsynced,
                        )

    def resolved_active_work_node_ids(self) -> Sequence[str]:
        """Return active work node IDs including any temporary companion-challenge binding."""
        return self.active_work_node_ids() or self.temporary_bound_node_ids

    def begin_turn_active_work_attempt(self) -> None:
        """Open live active-work tracking for the start of an active LLM turn attempt."""
        tracker = self.active_turn_work
        if tracker is None:
            return
        track_nodes = self.participates_in_node_active_work()
        if track_nodes:
            self.base_workflow.on_member_turn_attempt_started(self)
        tracker.begin_attempt(
            self.base_workflow,
            self.resolved_active_work_node_ids() if track_nodes else (),
            track_node_work=track_nodes,
        )

    def sync_turn_active_work_bindings(self) -> None:
        """Transition 1D pool active-work spans immediately when a tool changes node bindings mid-turn."""
        if self.active_turn_work is not None:
            track_nodes = self.participates_in_node_active_work()
            self.active_turn_work.sync_bindings(
                self.base_workflow,
                self.resolved_active_work_node_ids() if track_nodes else (),
                track_node_work=track_nodes,
            )

    def attribute_unbound_turn_work(self, exploration_id: str) -> None:
        """Flush any currently unbound turn segment onto `exploration_id` (one-shot triage/return/#0)."""
        if self.active_turn_work is not None and self.participates_in_node_active_work():
            self.active_turn_work.attribute_unbound(self.base_workflow, exploration_id)

    def end_turn_active_work_attempt(self) -> None:
        """Close the active turn segment at attempt exit and notify workflow accounting hooks."""
        tracker = self.active_turn_work
        if tracker is None or not tracker.attempt_active:
            return
        track_nodes = self.participates_in_node_active_work()
        reported, started_clock, ended_clock = tracker.end_attempt(
            self.base_workflow,
            self.resolved_active_work_node_ids() if track_nodes else (),
            track_node_work=track_nodes,
        )
        self.accumulated_turn_seconds += max(0.0, float(ended_clock) - float(started_clock))
        if track_nodes:
            self.base_workflow.on_member_turn_attempt_finished(
                self,
                credited_by_node=reported,
                started_clock=started_clock,
                ended_clock=ended_clock,
            )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Return exploration ID(s) owning tokens consumed in the current turn, or `()` for session overhead."""
        return ()

    def active_work_node_ids(self) -> tuple[str, ...]:
        """Return exploration ID(s) actively worked on at this instant of the turn."""
        return self.active_usage_node_ids()

    async def recover_after_turn_error(
        self,
        error: BaseException,
        *,
        attempt: int,
        limit: int,
        step: str,
    ) -> tuple[int, bool]:
        """Return the retry count and whether to resume waiting for the original dispatch.

        Called by `request_submission` and `run_unstructured_turn` using `TRANSIENT_TURN_RETRY_LIMIT`
        so network recovery stays independent of `--max-attempts`. Fails fast on quota/auth
        exhaustion, shutdown, closed runtimes, or when `reconnect()` cannot restore the member.

        Recovery flow:
            classify_turn_error --> quota/auth --> mark FAILED & raise
                                --> attempt > limit (transient) --> state READY (preserve instance & session) & raise
                                --> backoff sleep --> runtime healthy?
                                    +-- Yes --> resume a late start, otherwise resend
                                    +-- No  --> `reconnect()`
                                        +-- True  --> state READY --> resend
                                        +-- False --> mark FAILED & raise immediately
                                        +-- transient error --> reclassify & retry until limit
        """
        label = (
            f"{self.get_full_name()} ({self.agent_runtime.agent_config.model})"
            if self.agent_runtime.agent_config.model
            else self.get_full_name()
        )
        while True:
            if self.base_workflow.shutting_down or self.state in (
                AgentState.RETIRED,
                AgentState.FAILED,
            ):
                raise error
            detail = str(error).strip() or type(error).__name__
            if SESSION_AUTH_EXPIRED_RE.search(detail) or INVALID_API_KEY_RE.search(detail):
                self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, True)
            typed_error, base_delay = classify_turn_error(
                label, error, model_verified=self.model_verified
            )
            if isinstance(typed_error, AgentContextOverflowError):
                raise typed_error from error
            if isinstance(typed_error, (AgentQuotaExhaustedError, AgentNonRetryableTurnError)):
                if isinstance(typed_error, AgentQuotaExhaustedError):
                    typed_error.agent = self
                await self.set_state(AgentState.FAILED)
                raise typed_error from error
            if attempt > limit:
                if self.state not in (AgentState.RETIRED, AgentState.FAILED):
                    await self.set_state(AgentState.READY)
                raise typed_error from error

            delay = min(self.MAX_TRANSIENT_BACKOFF_SECONDS, base_delay * (2 ** (attempt - 1)))
            logger.warning(
                "{agent} transient error during {step} (retry {attempt}/{limit}), retrying in {delay:.0f}s: {error}",
                agent=self.get_full_name(),
                step=step,
                attempt=attempt,
                limit=limit,
                delay=delay,
                error=error,
            )
            await asyncio.sleep(delay)
            if self.base_workflow.shutting_down:
                raise typed_error from error
            if await self.agent_runtime.is_healthy():
                # A late start may have already completed during backoff. Read its result once.
                return attempt, isinstance(error, PromptStartTimeout) and (
                    self.agent_runtime.last_prompt_accepted
                    or self.agent_runtime.failure is not None
                )
            logger.info(
                "{} control channel disconnected; restarting member runtime",
                self.get_full_name(),
            )
            try:
                reconnected = await self.agent_runtime.reconnect(
                    initial_state=AgentState.READY.value
                )
            except TURN_RUNTIME_EXCEPTIONS as reconnect_error:
                if (
                    self.base_workflow.shutting_down
                    or self.state in (AgentState.RETIRED, AgentState.FAILED)
                    or self.agent_runtime.closed
                ):
                    raise reconnect_error from error
                logger.warning(
                    "{} reconnect attempt failed: {}", self.get_full_name(), reconnect_error
                )
                error = reconnect_error
                attempt += 1
                continue
            if not reconnected:
                await self.set_state(AgentState.FAILED)
                raise typed_error from error
            self.compaction_detected_since_last_step = True
            self.state = AgentState.READY
            return attempt, False

    def observe_turn_prompt_tokens(
        self,
        current_prompt_tokens: int,
        *,
        compaction_events: int | None = None,
        call_count: int | None = None,
        conversation_key: str | None = None,
    ) -> bool:
        """Detect harness-agnostic context compaction across single calls and multi-tool steps."""
        return observe_agent_prompt_tokens(
            self,
            current_prompt_tokens,
            compaction_events=compaction_events,
            call_count=call_count,
            conversation_key=conversation_key,
        )

    def seed_active_prompt_trace(
        self,
        *,
        latest_prompt_tokens: int,
        peak_prompt_tokens: int,
        compaction_events: int,
        call_count: int = 0,
        conversation_key: str,
    ) -> None:
        """Hydrate active-conversation prompt metrics from disk after `forersi resume`."""
        if (
            self.last_observed_prompt_tokens > 0
            or self.observed_compaction_events > 0
            or self.observed_call_count > 0
        ):
            return
        self.observed_conversation_key = conversation_key
        self.last_observed_prompt_tokens = max(0, latest_prompt_tokens)
        self.peak_prompt_tokens = max(self.last_observed_prompt_tokens, peak_prompt_tokens)
        self.observed_compaction_events = max(0, compaction_events)
        self.observed_call_count = max(0, call_count)

    def consume_compaction_notice(self) -> bool:
        """Return whether compaction or reconnect occurred since the previous step and clear the flag."""
        was_compacted = self.compaction_detected_since_last_step
        self.compaction_detected_since_last_step = False
        return was_compacted

    def compaction_reanchor_paths(self) -> tuple[Path, ...]:
        """Return workflow reference files this role may re-read after compaction or rotation.

        Blind `Checker` roles always return `()` so derived briefs or author state cards never
        leak into fresh zero-poisoning verification passes.
        """
        if self.role_name == "Checker":
            return ()
        return tuple(
            path for path in self.base_workflow.compaction_reanchor_paths(self) if path.is_file()
        )

    def build_compaction_reanchor_note(self) -> str:
        """Build a compact (`<= 1 KB`) on-disk re-anchor reminder after compaction or reconnect."""
        return build_agent_compaction_note(self, max_bytes=self.MAX_REANCHOR_NOTE_BYTES)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Return optional live role state bullets included in this agent's rotation handoff card."""
        return ()

    async def rotate_conversation_if_needed(self) -> bool:
        """Rotate to a fresh conversation with an on-disk handoff card when thresholds are met."""
        return await rotate_agent_conversation(self)

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: "BaseAgent | str | None" = None,
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Prepend unread inbox messages, arm `expected_tool_calls`, and dispatch `message`.

        Called by `request_submission`, unstructured role steps (`study_framework`), and
        live task-revision steering (`TaskDefaultWorkflow.update_task_to_agents`).

        Delivery flow:
            steer --> completed step? return False so the caller can queue the original notice
            queue --> wait_for_operator_turn() --> arm StepToolCalls tracker --> drain inbox
                                     --> agent_runtime.send_message(mode="queue" | "steer")
                                         +-- send error --> restore drained inbox messages --> raise
                                         +-- queued     --> set_state(RUNNING)
        """
        if mode == "queue":
            self.sync_accessible_directories()
            await self.refresh_tools_if_needed()
            await self.agent_runtime.wait_for_operator_turn()
            # The previous dispatch owns its notices until its delivery is resolved.
            if self.agent_runtime.has_pending_prompt:
                await self.agent_runtime.wait_for_settle()
        if self.state in (AgentState.RETIRED, AgentState.FAILED):
            raise RuntimeError(
                f"{self.agent_name} is {self.state.value} and cannot receive workflow prompts."
            )
        if mode == "steer" and self.agent_runtime.step_completed:
            return False
        if mode == "steer" and self.state != AgentState.RUNNING:
            raise RuntimeError(
                f"{self.agent_name} is not running a workflow turn (`{self.state.value}`)."
            )

        previous_step_tool_calls = self.step_tool_calls
        if mode == "queue":
            self.collect_undelivered_messages()
            self.agent_runtime.reset_step_completion()
        if expected_tool_calls is not None:
            attempt_number = 1
            preserved_tools: set[str] = set()
            if (
                previous_step_tool_calls is not None
                and previous_step_tool_calls.expected == expected_tool_calls
            ):
                if previous_step_tool_calls.outcome == "not_submitted":
                    attempt_number = previous_step_tool_calls.attempt_number + 1
                    preserved_tools = set(previous_step_tool_calls.successful_tools)
                elif previous_step_tool_calls.outcome == "interrupted":
                    attempt_number = previous_step_tool_calls.attempt_number
                    preserved_tools = set(previous_step_tool_calls.successful_tools)
            self.step_tool_calls = StepToolCalls(
                expected_tool_calls,
                attempt_number,
                completion_check=completion_check,
                successful_tools=preserved_tools,
            )
        elif (
            mode == "queue"
            and previous_step_tool_calls is not None
            and previous_step_tool_calls.outcome is not None
        ):
            self.step_tool_calls = None

        pending = self.take_inbox() if mode == "queue" else []
        previous_prompt_accepted = self.agent_runtime.last_prompt_accepted
        reanchor_triggered = False
        pending_handoff: str | None = None
        if mode == "queue":
            self.last_dispatched_inbox = pending
            self.agent_runtime.last_prompt_accepted = False
            pending_handoff = consume_pending_turn1_briefing(self)
            if not self.agent_runtime.operator_chat_owned:
                reanchor_triggered = self.consume_compaction_notice()
            self.last_dispatched_compaction_reanchor = (
                reanchor_triggered and pending_handoff is None
            )
            self.last_dispatched_handoff = pending_handoff is not None
        try:
            composed = message
            if pending_handoff:
                composed = f"{pending_handoff}\n\n{composed}"
            elif reanchor_triggered:
                reanchor_note = self.build_compaction_reanchor_note().strip()
                if reanchor_note:
                    composed = f"{reanchor_note}\n\n{composed}"
                if not self.agent_runtime.operator_chat_owned and self.role_name not in (
                    "Coordinator",
                    "Checker",
                    "Watchdog",
                ):
                    composed = append_working_register_reminder(
                        composed,
                        self.base_workflow.session_directory,
                        active_step=self.active_step_name,
                        active_member=self.get_full_name(),
                        compaction_events=self.observed_compaction_events,
                        compaction_reanchor_due=True,
                    )
            if pending:
                now = datetime.now(UTC).astimezone().isoformat(sep=" ", timespec="seconds")
                inbox_json = format_bounded_inbox_json(
                    pending,
                    max_bytes=self.MAX_DRAINED_INBOX_BYTES,
                )
                composed = f"Workflow notices:\n{inbox_json}\n\n[Current time: {now}]\n{composed}"
            await self.agent_runtime.send_message(
                composed, mode=mode, sender=self.sender_label(sender)
            )
        except BaseException:
            # Restore step tracking, compaction re-anchor flag, and unsent inbox items ahead of newer arrivals.
            self.step_tool_calls = previous_step_tool_calls
            if mode == "queue":
                self.last_dispatched_inbox = []
                self.agent_runtime.last_prompt_accepted = previous_prompt_accepted
                self.last_dispatched_compaction_reanchor = False
                self.last_dispatched_handoff = False
                if reanchor_triggered and pending_handoff is None:
                    self.compaction_detected_since_last_step = True
            self.inbox = coalesce_inbox_messages(
                [*pending, *self.inbox],
                max_messages=self.MAX_INBOX_MESSAGES,
            )
            raise

        if mode == "queue" and self.state in (
            AgentState.READY,
            AgentState.QUEUED,
            AgentState.SLEEPING,
            AgentState.PAUSED,
        ):
            await self.set_state(AgentState.RUNNING)
        return True

    async def wait_for_settle(self) -> None:
        """Wait for the active native turn to complete, settling orphaned post-submission waiters in place."""
        started = time.monotonic()

        async def log_pending_turn() -> None:
            while True:
                await asyncio.sleep(self.TURN_WAIT_LOG_INTERVAL_SECONDS)
                calls = self.active_step_calls
                submitted = (
                    ", ".join(sorted(calls.successful_tools))
                    if calls and calls.successful_tools
                    else "none"
                )
                logger.warning(
                    "{agent} turn still pending (step={step}, attempt={attempt}, elapsed={elapsed:.1f}s, "
                    "submitted_tools={submitted})",
                    agent=self.get_full_name(),
                    step=calls.expected.step if calls else (self.active_step_name or "unscoped"),
                    attempt=calls.attempt_number if calls else "-",
                    elapsed=time.monotonic() - started,
                    submitted=submitted,
                )

        watcher = asyncio.create_task(log_pending_turn())
        linger_settler = asyncio.create_task(self.agent_runtime.settle_lingering_completed_turn())
        usage_refresher = asyncio.create_task(self.stream_inflight_turn_usage())
        settled_cleanly = False
        try:
            await self.agent_runtime.wait_for_settle()
            settled_cleanly = self.pending_kick is None
        finally:
            for helper in (watcher, linger_settler, usage_refresher):
                helper.cancel()
                with suppress(asyncio.CancelledError):
                    await helper
            self.collect_undelivered_messages(turn_settled=settled_cleanly)
        if self.state == AgentState.RUNNING:
            await self.set_state(self.idle_state)

    async def stream_inflight_turn_usage(self) -> None:
        """Refresh incremental token/USD billing mid-turn whenever live transcript bytes advance."""
        last_activity = 0.0
        last_mtime = 0.0
        emergency_compaction_steered = False
        while not self.base_workflow.shutting_down:
            await asyncio.sleep(self.INFLIGHT_USAGE_REFRESH_SECONDS)
            current_activity = self.agent_runtime.last_stream_activity_at
            current_mtime = 0.0
            with suppress(OSError):
                for path in self.agent_runtime.conversation_files():
                    current_mtime = max(current_mtime, path.stat().st_mtime)
            if current_activity <= last_activity and current_mtime <= last_mtime:
                continue
            last_activity = current_activity
            last_mtime = current_mtime
            with suppress(OSError, ValueError, sqlite3.Error):
                self.base_workflow.record_member_turn_usage(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )
            if (
                not emergency_compaction_steered
                and not self.agent_runtime.operator_chat_owned
                and self.observed_compaction_events >= 3
                and not self.agent_runtime.step_completed
            ):
                emergency_compaction_steered = True
                with suppress(*TURN_RUNTIME_EXCEPTIONS):
                    await self.agent_runtime.send_message(
                        "[Host context watermark notice] This turn has accumulated >= 3 context "
                        "compactions. Stabilize your current edit, run its fast probe, and submit "
                        "the active step tool cleanly so the host can rotate onto a fresh window.",
                        mode="steer",
                        sender="workflow",
                    )

    def consume_pending_kick(self, generation: int) -> KickDirective | None:
        """Pop and return the `KickDirective` targeting `generation`, or `None`."""
        if self.pending_kick is not None and self.pending_kick[0] == generation:
            directive = self.pending_kick[1]
            self.pending_kick = None
            return directive
        return None

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: "BaseAgent | str | None" = None,
    ) -> bool:
        """Interrupt an active healthy turn out-of-band to inject an urgent factual update.

        Never acquires `self.foreground_turn_lock`. Preserves the active session/thread ID so the
        suspended `wait_for_settle()` continues seamlessly until the steered turn completes. If the
        agent is currently idle or already finished its step, buffers `message` in `self.inbox`.
        """
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("preempt_and_steer requires a non-empty factual message.")
        async with self.preempt_lock:
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.closed
                or self.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                return False
            sender_label = self.sender_label(sender)
            if (
                self.state != AgentState.RUNNING
                or self.agent_runtime.step_completed
                or not self.agent_runtime.turn_active
            ):
                self.add_to_inbox(cleaned, sender=sender_label)
                return False
            notice = f"[Urgent factual update from {sender_label}]\n{cleaned}"
            if not self.agent_runtime.operator_chat_owned and self.role_name not in (
                "Coordinator",
                "Checker",
                "Watchdog",
            ):
                notice = append_working_register_reminder(
                    notice,
                    self.base_workflow.session_directory,
                    active_step=self.active_step_name,
                    active_member=self.get_full_name(),
                    compaction_events=self.observed_compaction_events,
                    latest_steers=(cleaned,),
                )
            steered = await self.agent_runtime.preempt_and_steer(notice, sender=sender_label)
            self.base_workflow.record_member_turn_usage(
                self,
                node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
            )
            return steered

    async def kick_and_respawn(self, directive: KickDirective) -> bool:
        """Kill a poisoned turn out-of-band, archive its transcript, reset dirty files, and arm Turn 1.

        Never waits on `self.foreground_turn_lock`. Flushes monotonic token/USD billing immediately
        after archiving the killed conversation, exports any uncommitted workspace diff to
        `directive.archive_patch_path` before hard-resetting `directive.reset_workspace_path`,
        clears poisoned inbox notices, persists the four-section `Turn1Briefing`, and unblocks any
        suspended `request_submission` / `run_unstructured_turn` with `AgentKickedTurnError`.
        """
        async with self.preempt_lock:
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.operator_chat_owned
                or self.agent_runtime.closed
                or self.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                return False
            self.pending_tool_refresh = False
            if self.foreground_turn_lock.locked() or self.agent_runtime.turn_active:
                self.pending_kick = (self.turn_attempt_generation, directive)
            try:
                await self.agent_runtime.kick_and_archive_conversation()
            finally:
                self.base_workflow.record_member_turn_usage(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )

            if directive.reset_workspace_path:
                archive_target = (
                    Path(directive.archive_patch_path) if directive.archive_patch_path else None
                )
                await asyncio.to_thread(
                    archive_and_reset_git_workspace,
                    Path(directive.reset_workspace_path),
                    archive_target,
                )

            self.clear_pending_inbox()
            self.clear_prompt_observation_state()
            write_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="kick",
                reason=directive.reason,
                role=self.role_name,
                planned=True,
                briefing=directive.briefing,
            )
            if not self.foreground_turn_lock.locked() and self.state == AgentState.RUNNING:
                await self.set_state(self.idle_state)
            self.base_workflow.publish_agent_states()
            return True

    def require_tool_submission(self, tool_name: str, *, allow_multiple: bool = False) -> None:
        """Guard a role MCP tool so it succeeds only during the step that requested it."""
        from mcp.server.mcpserver.exceptions import ToolError

        calls = self.active_step_calls
        if calls is None or tool_name not in calls.expected.tools:
            raise ToolError(f"The current step is not requesting {tool_name}.")
        if not allow_multiple and (tool_name in calls.successful_tools or calls.is_step_complete()):
            raise ToolError("The submission for this step has already been accepted.")

    # ------------------------------------------------------------------
    # Agent lifecycle transitions (`set_state`, `reset_conversation`, `close`)
    # ------------------------------------------------------------------

    @property
    def idle_state(self) -> AgentState:
        """Return post-turn resting state (`READY` for always-on Coordinator/entry, `SLEEPING` for workers)."""
        if self.role_name == "Coordinator" or self.agent_runtime.is_entry_pane:
            return AgentState.READY
        return AgentState.SLEEPING

    async def set_state(self, state: AgentState) -> None:
        """Transition `self.state` and update the agent's status badge in the terminal sidebar."""
        if self.state != state:
            self.state = state
            self.base_workflow.publish_agent_states()
            await self.agent_runtime.publish_agent_state_to_pane(
                self.base_workflow.effective_sidebar_state(self)
            )

    def promote_paused_entry_state(self) -> None:
        """Promote a standby `PAUSED` entry agent to `READY` when its interactive CLI wakes."""
        if self.state == AgentState.PAUSED:
            self.state = AgentState.READY
            self.base_workflow.publish_agent_states()
            if self.on_entry_activated is not None:
                self.on_entry_activated()

    async def reset_conversation(self, *, allow_operator_chat_reset: bool = False) -> bool:
        """Archive and reset this member's native conversation at a clean unit-of-work boundary."""
        self.pending_tool_refresh = False
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or (self.agent_runtime.operator_chat_owned and not allow_operator_chat_reset)
            or self.agent_runtime.closed
        ):
            return False
        reset = await self.agent_runtime.reset_conversation()
        self.collect_undelivered_messages()
        if reset:
            clear_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
            )
            self.clear_prompt_observation_state()
            self.agent_runtime.live_model_selection = None
            self.base_workflow.publish_agent_states()
        return reset

    def clear_prompt_observation_state(self) -> None:
        """Reset per-conversation prompt token, compaction, and handoff watermarks."""
        self.last_observed_prompt_tokens = 0
        self.peak_prompt_tokens = 0
        self.observed_compaction_events = 0
        self.observed_call_count = 0
        self.observed_conversation_key = ""
        self.compaction_detected_since_last_step = False
        self.last_dispatched_compaction_reanchor = False
        self.last_dispatched_handoff = False

    async def refresh_tools_if_needed(self) -> bool:
        """Reconnect the live CLI in place when MCP tools, runtime config, or account profile changed."""
        self.agent_runtime.sync_profile_reload_if_needed()
        profile_reload_pending = self.agent_runtime.profile_reload_pending
        config_restart_pending = self.agent_runtime.config_restart_pending
        if (
            not self.pending_tool_refresh
            and not config_restart_pending
            and not profile_reload_pending
        ):
            return False
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or self.agent_runtime.closed
            or self.agent_runtime.dormant
        ):
            self.pending_tool_refresh = False
            if self.agent_runtime.dormant or self.agent_runtime.closed:
                self.agent_runtime.acknowledge_profile_reload()
            return False
        if self.agent_runtime.is_entry_pane:
            if not profile_reload_pending:
                self.pending_tool_refresh = False
                self.agent_runtime.config_restart_pending = False
                return False
            if self.agent_runtime.turn_active:
                return False
        if (
            config_restart_pending
            and not self.pending_tool_refresh
            and await self.agent_runtime.is_healthy()
        ):
            # Respect each runtime's own idle-boundary guard (`is_healthy()` checks no in-flight turn).
            return False
        self.pending_tool_refresh = False
        allow_fresh_idle = profile_reload_pending and not self.agent_runtime.turn_active
        if (
            not allow_fresh_idle
            and not self.agent_runtime.has_saved_conversation()
            and self.agent_runtime.last_prompt_accepted
        ):
            if profile_reload_pending:
                self.agent_runtime.acknowledge_profile_reload()
            return False
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            reconnected = await self.agent_runtime.reconnect(initial_state=self.state.value)
            if reconnected:
                self.agent_runtime.acknowledge_profile_reload()
                logger.info(
                    "{} reconnected in place to apply updated tools or runtime config while preserving conversation",
                    self.get_full_name(),
                )
            return reconnected
        return False

    async def close(self) -> None:
        """Retire or pause the agent, close its native runtime, and release its scheduler slot."""
        self.step_tool_calls = None
        fast = self.base_workflow.shutting_down
        pausing = fast and bool(self.base_workflow.stop_reason)
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self.agent_scheduler.release, self)
            cleanup.callback(self.collect_undelivered_messages)
            cleanup.push_async_callback(self.agent_runtime.close, fast=fast)
            if pausing:
                await self.set_state(AgentState.PAUSED)
            else:
                self.state = AgentState.RETIRED
                self.base_workflow.publish_agent_states()

    def get_full_name(self) -> str:
        """Return the agent's workgroup-qualified address (`workgroup_name/agent_name`)."""
        return f"{self.workgroup.workgroup_name}/{self.agent_name}"

    # ------------------------------------------------------------------
    # Workflow notice buffer delivered natively at turn start
    # ------------------------------------------------------------------

    @staticmethod
    def sender_label(sender: "BaseAgent | str | None") -> str:
        """Use the same address for immediately queued and deferred notices."""
        if isinstance(sender, BaseAgent):
            return sender.get_full_name()
        return sender if sender is not None else "workflow"

    def add_to_inbox(
        self,
        message: str,
        *,
        sender: "BaseAgent | str | None" = None,
        coalesce_key: str | None = None,
    ) -> None:
        """Append or coalesce a workflow/teammate notice without interrupting an active turn."""
        sender_label = self.sender_label(sender)
        clean_key = (
            coalesce_key.strip() if isinstance(coalesce_key, str) and coalesce_key.strip() else None
        )
        entry: InboxMessage
        if clean_key is not None:
            self.inbox = [
                existing for existing in self.inbox if existing.get("coalesce_key") != clean_key
            ]
            entry = {
                "sender": sender_label,
                "message": message,
                "coalesce_key": clean_key,
            }
        else:
            self.inbox = [
                existing
                for existing in self.inbox
                if not (
                    existing.get("sender") == sender_label
                    and existing.get("message") == message
                    and not existing.get("coalesce_key")
                )
            ]
            entry = {
                "sender": sender_label,
                "message": message,
            }
        self.inbox.append(entry)
        if len(self.inbox) > self.MAX_INBOX_MESSAGES:
            del self.inbox[: -self.MAX_INBOX_MESSAGES]
        self.on_inbox_message(sender=sender if isinstance(sender, BaseAgent) else None)

    def on_inbox_message(self, *, sender: "BaseAgent | None") -> None:
        """Hook invoked whenever a workflow or escalation notice is queued in `self.inbox`."""

    def pending_inbox(self) -> list[InboxMessage]:
        """Snapshot unread messages without taking ownership from an active dispatch."""
        pending = [] if self.agent_runtime.last_prompt_accepted else self.last_dispatched_inbox
        steers: list[InboxMessage] = [
            {"sender": str(entry["sender"]), "message": str(entry["message"])}
            for entry in self.agent_runtime.steers
        ]
        return coalesce_inbox_messages(
            [*pending, *steers, *self.inbox],
            max_messages=self.MAX_INBOX_MESSAGES,
        )

    def clear_pending_inbox(self) -> None:
        """Discard the same unread notices that a checkpoint would save."""
        self.last_dispatched_inbox.clear()
        self.agent_runtime.clear_steers()
        self.inbox.clear()

    def collect_undelivered_messages(self, *, turn_settled: bool = False) -> None:
        """Move unresolved notices back to the inbox and clear pending handoff on clean settlement."""
        if self.agent_runtime.has_pending_prompt:
            return
        accepted = self.agent_runtime.last_prompt_accepted
        if not accepted and self.last_dispatched_compaction_reanchor:
            self.compaction_detected_since_last_step = True
        if turn_settled:
            if accepted and self.last_dispatched_handoff:
                clear_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                )
            self.last_dispatched_handoff = False
        self.last_dispatched_compaction_reanchor = False
        pending = self.pending_inbox()
        self.clear_pending_inbox()
        self.inbox = pending

    def take_inbox(self) -> list[InboxMessage]:
        """Atomically drain and return all currently queued inbox notices."""
        pending, self.inbox = self.inbox, []
        return pending

    # ------------------------------------------------------------------
    # Step tool-call tracking and diagnostics helpers
    # ------------------------------------------------------------------

    @property
    def active_step_calls(self) -> StepToolCalls | None:
        """Return the unsettled `StepToolCalls` tracker for the current turn, or `None`."""
        calls = self.step_tool_calls
        return calls if calls is not None and calls.outcome is None else None

    def tool_submission_status(self, *, max_attempts: int) -> ToolSubmissionStatus:
        """Evaluate and latch the tool-submission outcome after a native turn settles.

        Note: `completion_check` controls early turn interruption (`notify_step_completed`) and
        interrupted-turn salvage, whereas multi-item callers (e.g. `ExperimenterAgent`) inspect
        per-turn progress between settled turns to refresh remaining item lists cleanly.
        """
        calls = self.step_tool_calls
        if calls is None:
            raise RuntimeError("The settled step did not declare its expected tool calls.")
        if calls.outcome is None or calls.outcome == "interrupted":
            if calls.has_expected_tool_calls() or (
                calls.completion_check is not None and calls.completion_check()
            ):
                calls.outcome = "submitted"
            elif calls.attempt_number >= max_attempts:
                calls.outcome = "exceed_limit_try"
            else:
                calls.outcome = "not_submitted"
        return calls.outcome

    def observe_tool_submission(self, tool: AgentTool) -> AgentTool:
        """Wrap `tool` to record accepted submissions and `ToolError` rejections per step attempt."""
        from mcp.server.mcpserver.exceptions import ToolError

        @wraps(tool)
        async def observed(*args: object, **kwargs: object) -> dict[str, object]:
            # Bind to the step active when the call began so late completions never leak across steps.
            step_tool_calls = self.active_step_calls
            self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
            try:
                result = await tool(*args, **kwargs)
            except ToolError as error:
                logger.warning(
                    "{agent} tool {tool} rejected (step={step}, attempt={attempt}): {error}",
                    agent=self.get_full_name(),
                    tool=tool.__name__,
                    step=step_tool_calls.expected.step if step_tool_calls else "unscoped",
                    attempt=step_tool_calls.attempt_number if step_tool_calls else "-",
                    error=error,
                )
                if step_tool_calls is not None and step_tool_calls.outcome is None:
                    step_tool_calls.tool_errors.append((tool.__name__, str(error)))
                raise
            except Exception as error:
                detail = f"{tool.__name__}: {type(error).__name__}: {error}"
                self.last_unexpected_tool_error = detail
                if step_tool_calls is not None and step_tool_calls.outcome is None:
                    step_tool_calls.tool_errors.append((tool.__name__, detail))
                raise
            finally:
                self.sync_turn_active_work_bindings()
            if (
                step_tool_calls is not None
                and step_tool_calls.outcome is None
                and tool.__name__ in step_tool_calls.expected.tools
            ):
                step_tool_calls.successful_tools.add(tool.__name__)
                if step_tool_calls.is_step_complete():
                    self.agent_runtime.notify_step_completed()
                logger.info(
                    "{agent} submitted tool {tool} (step={step}, attempt={attempt})",
                    agent=self.get_full_name(),
                    tool=tool.__name__,
                    step=step_tool_calls.expected.step,
                    attempt=step_tool_calls.attempt_number,
                )
            if (
                self.agent_runtime.operator_chat_owned
                and isinstance(result, dict)
                and tool.__name__ != "rotate_coordinator_session"
            ):
                with suppress(OSError, ValueError, sqlite3.Error):
                    self.base_workflow.record_member_turn_usage(self)
                rotation_reason = should_rotate_conversation(
                    compaction_events=self.observed_compaction_events,
                    latest_prompt_tokens=self.last_observed_prompt_tokens,
                    auto_compact_tokens=self.agent_runtime.effective_auto_compact_tokens(),
                    call_count=self.observed_call_count,
                )
                if rotation_reason is not None and not getattr(
                    self, "operator_rotation_requested", False
                ):
                    result = {
                        **result,
                        "context_rotation_notice": (
                            f"[CONTEXT ROTATION DUE ({rotation_reason})] Your Coordinator "
                            "conversation has accumulated multiple context compactions. After "
                            "answering the user's current request, ask in one plain sentence "
                            "whether to refresh the Coordinator conversation now (preserving all "
                            "verbatim user prompts, recent visible dialogue, and live ledgers), "
                            "and call `rotate_coordinator_session` once the user agrees."
                        ),
                    }
                elif self.consume_compaction_notice():
                    result = {
                        **result,
                        "context_reanchor_notice": (
                            "[CONTEXT RE-ANCHOR DUE] Context compaction occurred. Re-read "
                            "`shared/operator_intent.md` and `shared/decision_ledger.md` before "
                            "modifying task charters or steering workers."
                        ),
                    }
            return result

        return observed

    def log_step_attempt(
        self,
        expected: ExpectedToolCalls,
        *,
        status: ToolSubmissionStatus,
        limit: int,
        attempt_elapsed: float,
        total_elapsed: float,
    ) -> None:
        """Emit structured completion or retry diagnostics after a step turn settles."""
        calls = self.step_tool_calls
        assert calls is not None
        if status == "submitted":
            logger.info(
                "{agent} completed step {step} in {attempts}/{limit} attempt(s) ({elapsed:.1f}s)",
                agent=self.get_full_name(),
                step=expected.step,
                attempts=calls.attempt_number,
                limit=limit,
                elapsed=total_elapsed,
            )
            return
        submitted = ", ".join(sorted(calls.successful_tools)) or "none"
        errors = "; ".join(f"{name}: {msg}" for name, msg in calls.tool_errors) or "none"
        logger.warning(
            "{agent} step {step} {status} (attempt {attempt}/{limit}, expected={expected}, "
            "submitted={submitted}, attempt_elapsed={attempt_elapsed:.1f}s, total_elapsed={total_elapsed:.1f}s, "
            "tool_errors={errors})",
            agent=self.get_full_name(),
            step=expected.step,
            status=status,
            attempt=calls.attempt_number,
            limit=limit,
            expected=", ".join(sorted(expected.tools)),
            submitted=submitted,
            attempt_elapsed=attempt_elapsed,
            total_elapsed=total_elapsed,
            errors=errors,
        )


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


def classify_turn_error(
    agent_label: str,
    error: BaseException,
    *,
    model_verified: bool = False,
) -> tuple[AgentTurnError, float]:
    """Classify a native runtime failure into `(typed_error, base_backoff_seconds)`.

    Error taxonomy:
      1. `AgentQuotaExhaustedError` (`0.0s`): billing/credits/plan capacity (`402`) or static
         invalid API key, excluding per-minute/per-second burst rate limits.
      2. `AgentContextOverflowError` (`0.0s`): prompt/context window overflow (`context_length_exceeded`,
         `prompt is too long`, `turn ended: MAX_TOKENS`) eligible for automatic conversation rotation.
      3. `AgentNonRetryableTurnError` (`0.0s`): operator cancellation, interactive prompt block,
         safety/recitation stop, missing conversation/thread ID, or explicit invalid/unknown model
         error before `model_verified` is established.
      4. `AgentTransientTurnError` (`5.0s` base): recoverable CLI session login expiry / account
         switch (`401` / `not logged in` / `auth timed out`), upstream `404 Requested entity was
         not found`, `408`/`429`/`500`/`502`/`503`/`504`/`529`, overload, or burst
         `RESOURCE_EXHAUSTED`.
      5. `AgentTransientTurnError` (`2.0s` base): local socket, IPC, or stream transport glitches.
    """
    if isinstance(error, AgentKickedTurnError):
        return error, 0.0
    if isinstance(error, AgentQuotaExhaustedError):
        return error, 0.0
    if isinstance(error, AgentContextOverflowError):
        return error, 0.0
    if isinstance(error, AgentNonRetryableTurnError):
        return error, 0.0
    detail = str(error).strip() or type(error).__name__
    is_quota_phrase = bool(QUOTA_EXHAUSTED_RE.search(detail)) or (
        bool(GENERIC_QUOTA_EXCEEDED_RE.search(detail))
        and not bool(BURST_RATE_LIMIT_RE.search(detail))
    )
    if is_quota_phrase:
        return (
            AgentQuotaExhaustedError(
                f"Model quota or billing limit reached on {agent_label}: {detail}"
            ),
            0.0,
        )
    if INVALID_API_KEY_RE.search(detail):
        return (
            AgentQuotaExhaustedError(f"Authentication key rejected on {agent_label}: {detail}"),
            0.0,
        )
    if CONTEXT_OVERFLOW_RE.search(detail):
        return AgentContextOverflowError(f"{agent_label} context window exceeded: {detail}"), 0.0
    if NON_RETRYABLE_TURN_RE.search(detail) or (
        not model_verified and INVALID_MODEL_RE.search(detail)
    ):
        return AgentNonRetryableTurnError(f"{agent_label} turn aborted: {detail}"), 0.0
    base_delay = (
        5.0
        if (UPSTREAM_TRANSIENT_RE.search(detail) or SESSION_AUTH_EXPIRED_RE.search(detail))
        else 2.0
    )
    return AgentTransientTurnError(f"{agent_label} turn interrupted: {detail}"), base_delay


def first_recoverable_fault(error: BaseException) -> AgentTurnError | None:
    """Return the first `AgentTurnError` leaf inside `error` or `BaseExceptionGroup`."""
    if isinstance(error, AgentTurnError):
        return error
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            if (found := first_recoverable_fault(child)) is not None:
                return found
    return None


def extract_quota_errors(error: BaseException) -> list[AgentQuotaExhaustedError]:
    """Return leaf `AgentQuotaExhaustedError`s when `error` consists solely of quota faults."""
    if isinstance(error, AgentQuotaExhaustedError):
        return [error]
    if isinstance(error, BaseExceptionGroup):
        collected: list[AgentQuotaExhaustedError] = []
        for child in error.exceptions:
            nested = extract_quota_errors(child)
            if not nested:
                return []
            collected.extend(nested)
        return collected
    return []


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


def step_model_tool_name(model_cls: type[BaseModel]) -> str:
    """Resolve the MCP tool name declared on `model_cls.tool_name` (or snake_case fallback)."""
    declared = getattr(model_cls, "tool_name", None)
    if isinstance(declared, str) and declared.strip():
        return declared.strip()
    return re.sub(r"(?<!^)(?=[A-Z])", "_", model_cls.__name__).lower()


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


def archive_and_reset_git_workspace(
    workspace_path: Path,
    archive_patch_path: Path | None = None,
) -> bool:
    """Export any dirty diff from `workspace_path` to `archive_patch_path`, then reset to `HEAD`.

    Called off the event loop by `BaseAgent.kick_and_respawn`. Stages intent-to-add (`git add -N .`)
    before `git diff --binary HEAD` so newly created untracked files are preserved inside the
    pathological `.patch` specimen before `git reset --hard HEAD` and `git clean -fdx` restore a
    clean checkout.
    """
    resolved = workspace_path.expanduser().resolve()
    if not resolved.is_dir() or not (resolved / ".git").exists():
        return False
    if archive_patch_path is not None:
        run_git(resolved, ["add", "-N", "."])
        diff_res = run_git(resolved, ["diff", "--binary", "HEAD"], binary=True)
        if diff_res.returncode == 0 and diff_res.stdout:
            archive_target = archive_patch_path.expanduser().resolve()
            archive_target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(
                archive_target,
                diff_res.stdout.decode("utf-8", errors="replace"),
            )
    reset_res = run_git(resolved, ["reset", "--hard", "HEAD"])
    clean_res = run_git(resolved, ["clean", "-fdx"])
    return reset_res.returncode == 0 and clean_res.returncode == 0
