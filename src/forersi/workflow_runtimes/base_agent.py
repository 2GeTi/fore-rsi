# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base agent role class managing step-scoped MCP submissions, turn lifecycles, and peer mail."""

import asyncio
import inspect
import json
import re
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import wraps
from subprocess import CalledProcessError
from typing import TYPE_CHECKING, ClassVar, Literal, TypedDict

import httpx2
from loguru import logger
from websockets.exceptions import WebSocketException

from forersi.agent_runtimes import (
    AgentTool,
    create_agent_runtime,
)
from forersi.agent_runtimes.base_runtime import MessageDeliveryMode
from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.workflow_runtimes.ephemeral_subagent import delegate_subagent

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workgroup import Workgroup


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


class InboxMessage(TypedDict):
    """Workflow notice queued for native delivery on an agent's next turn."""

    sender: str
    message: str


@dataclass(frozen=True)
class ExpectedToolCalls:
    """MCP tools required to complete a workflow step (`require_all=False` accepts any choice)."""

    step: str
    tools: frozenset[str]
    require_all: bool = True

    def __post_init__(self) -> None:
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
    r"|(?:you(?:'ve|\u2019ve| have) )?hit your (?:usage )?limit"
    r"|exhausted your capacity"
    r"|(?:daily|weekly|monthly) (?:spend |usage )?limit"
    r"|payment required"
    r"|\b(?:http|status)[_ =:]*402\b",
    re.IGNORECASE,
)

GENERIC_QUOTA_EXCEEDED_RE = re.compile(
    r"quota[_ ]exceeded|resource[_ ]exhausted[^\n]{0,120}\bquota\b",
    re.IGNORECASE,
)

BURST_RATE_LIMIT_RE = re.compile(
    r"per[_ ](?:min(?:ute)?|sec(?:ond)?)\b"
    r"|(?:requests?|reqs?|tokens?)\s*(?:per|/)\s*(?:min(?:ute)?|sec(?:ond)?|m|s)\b"
    r"|(?<![.\w/-])(?:rpm|tpm|rps|tps)\b",
    re.IGNORECASE,
)

AUTH_EXPIRED_RE = re.compile(
    r"invalid[_ ]api[_ ]key"
    r"|api[_ ]key[_ ](?:not[_ ]valid|invalid)"
    r"|authentication[_ ]error"
    r"|token[_ ]expired"
    r"|not logged in"
    r"|\b(?:unauthorized|unauthenticated)\b"
    r"|\b(?:http|status)[_ =:]*401\b"
    r"|re-authenticate"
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

NON_RETRYABLE_TURN_RE = re.compile(
    r"turn ended: USER_CANCELED"
    r"|paused on an interactive tool confirmation"
    r"|\binput_required\b"
    r"|context[_ ]length[_ ]exceeded"
    r"|maximum context length"
    r"|prompt is too long"
    r"|turn ended: (?:MAX_TOKENS|MAX_TOKEN_BUDGET_EXCEEDED|SAFETY|RECITATION|TERMINAL_CUSTOM_HOOK)\b"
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


class AgentNonRetryableTurnError(AgentTurnError):
    """Raised immediately when a turn aborts due to operator cancellation, confirmation, or context limits."""


class AgentQuotaExhaustedError(AgentTurnError):
    """Raised immediately (without blind retries) when model quota, credits, or auth are exhausted."""

    def __init__(self, message: str, *, agent: "BaseAgent | None" = None) -> None:
        """Record `message` and the exhausted `agent` instance for role-slot failover."""
        super().__init__(message)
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


class BaseAgent:
    """Base class for workflow agent roles backed by a native CLI runtime (`AgentRuntime`).

    Subclasses set `role_name`, bind role-specific MCP tools with `register_agent_tool`,
    assign `self.system_prompt` in `__init__`, and drive turns natively through `AgentRuntime`
    (`request_submission()` or `send_message()`).
    """

    role_name: ClassVar[str]
    TURN_WAIT_LOG_INTERVAL_SECONDS: ClassVar[float] = 300.0
    TRANSIENT_TURN_RETRY_LIMIT: ClassVar[int] = 4
    MAX_TRANSIENT_BACKOFF_SECONDS: ClassVar[float] = 45.0
    DEFAULT_CONVERSATION_RESET_TOKENS: ClassVar[int] = 90_000
    CONTINUOUS_CONVERSATION_RESET_TOKENS: ClassVar[int] = 180_000

    def __init__(
        self,
        agent_name: str,
        workgroup: "Workgroup",
        agent_config: AgentConfig,
        *,
        workflow: "BaseWorkflow",
        tools: Sequence[AgentTool] = (),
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
        self.last_unexpected_tool_error: str | None = None
        self.inbox: list[InboxMessage] = workgroup.pop_saved_inbox(
            agent_name,
            role_prefix=self.role_name.lower(),
        )
        self.last_dispatched_inbox: list[InboxMessage] = []
        self.step_tool_calls: StepToolCalls | None = None
        self.subagent_condition = asyncio.Condition()
        self.active_ephemeral_subagents = 0
        bound_tools = list(tools)
        if not any(tool.__name__ == list_team_members.__name__ for tool in bound_tools):
            bound_tools.append(register_agent_tool(list_team_members, caller=self))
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
        )
        self.sync_extra_role_tools(workflow.extra_role_tools(self), initial=True)
        self.agent_runtime.on_model_selection_changed = workflow.publish_agent_states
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
        server = self.agent_runtime.tool_mcp
        for prior_name in self.extra_tool_names:
            with suppress(Exception):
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
    async def acquire_subagent_slot(self) -> AsyncIterator[None]:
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

        if self.step_tool_calls is not None and self.step_tool_calls.outcome is not None:
            self.step_tool_calls = None

        started = time.monotonic()
        active_prompt = prompt
        settled_prompt_after_turn = prompt
        prompt_accepted = False
        transient_failures = 0
        status: ToolSubmissionStatus = "not_submitted"
        self.active_step_name = expected.step
        self.base_workflow.publish_agent_states()
        try:
            while status == "not_submitted":
                attempt_started = time.monotonic()
                sent_this_attempt = False
                try:
                    await self.send_message(
                        active_prompt,
                        expected_tool_calls=expected,
                        completion_check=is_step_complete,
                    )
                    sent_this_attempt = True
                    await self.wait_for_settle()
                    self.model_verified = True
                    prompt_accepted = True
                except TURN_RUNTIME_EXCEPTIONS as error:
                    accepted_this_attempt = sent_this_attempt and self.agent_runtime.last_prompt_accepted
                    if sent_this_attempt and not accepted_this_attempt and self.last_dispatched_inbox:
                        self.restore_dispatched_inbox()
                    if accepted_this_attempt:
                        prompt_accepted = True
                    calls = self.step_tool_calls
                    if (
                        sent_this_attempt
                        and calls is not None
                        and calls.outcome is None
                        and calls.expected is expected
                        and (
                            calls.is_step_complete()
                            or (is_step_complete is not None and is_step_complete())
                        )
                    ):
                        calls.outcome = "submitted"
                        self.model_verified = True
                        if not self.base_workflow.shutting_down and not await self.agent_runtime.is_healthy():
                            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                                if await self.agent_runtime.reconnect(initial_state=AgentState.SLEEPING.value):
                                    self.state = AgentState.SLEEPING
                        if self.state == AgentState.RUNNING:
                            await self.set_state(AgentState.SLEEPING)
                        return True
                    # Disarm the interrupted turn without consuming a tool-validation attempt.
                    if sent_this_attempt and calls is not None and calls.expected is expected and calls.outcome is None:
                        calls.outcome = "interrupted"
                    transient_failures = await self.recover_after_turn_error(
                        error,
                        attempt=transient_failures + 1,
                        limit=self.TRANSIENT_TURN_RETRY_LIMIT,
                        step=expected.step,
                    )
                    if (
                        prompt_accepted
                        and active_prompt == settled_prompt_after_turn
                        and self.agent_runtime.has_saved_conversation()
                    ):
                        active_prompt = TRANSIENT_CONTINUATION_PROMPT
                    continue
                except BaseException:
                    # Disarm expected tools immediately on cancellation so a late native call cannot
                    # mutate workflow state after the caller releases its checkout or assignment.
                    if self.step_tool_calls is not None and self.step_tool_calls.expected is expected:
                        self.step_tool_calls = None
                    raise

                transient_failures = 0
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
            self.base_workflow.record_member_turn_usage(
                self, node_ids=self.active_usage_node_ids()
            )
            if self.active_step_name == expected.step:
                self.active_step_name = None
                self.base_workflow.publish_agent_states()

    async def run_unstructured_turn(self, prompt: str, *, step: str = "study") -> None:
        """Execute an unstructured turn without required tool submissions (such as `study_framework`)."""
        active_prompt = prompt
        prompt_accepted = False
        transient_failures = 0
        self.active_step_name = step
        self.base_workflow.publish_agent_states()
        try:
            while True:
                sent_this_attempt = False
                try:
                    await self.send_message(active_prompt)
                    sent_this_attempt = True
                    await self.wait_for_settle()
                    self.model_verified = True
                    return
                except TURN_RUNTIME_EXCEPTIONS as error:
                    accepted_this_attempt = sent_this_attempt and self.agent_runtime.last_prompt_accepted
                    if sent_this_attempt and not accepted_this_attempt and self.last_dispatched_inbox:
                        self.restore_dispatched_inbox()
                    if accepted_this_attempt:
                        prompt_accepted = True
                    transient_failures = await self.recover_after_turn_error(
                        error,
                        attempt=transient_failures + 1,
                        limit=self.TRANSIENT_TURN_RETRY_LIMIT,
                        step=step,
                    )
                    if prompt_accepted and self.agent_runtime.has_saved_conversation():
                        active_prompt = (
                            "Your previous turn was interrupted by a transient API or connection error. "
                            "Inspect any processes or files already modified so nothing is duplicated, "
                            "then continue from your existing context and finish the current step."
                        )
        finally:
            self.base_workflow.record_member_turn_usage(
                self, node_ids=self.active_usage_node_ids()
            )
            if self.active_step_name == step:
                self.active_step_name = None
                self.base_workflow.publish_agent_states()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Return exploration ID(s) owning tokens consumed in the current turn, or `()` for session overhead."""
        return ()

    async def recover_after_turn_error(
        self,
        error: BaseException,
        *,
        attempt: int,
        limit: int,
        step: str,
    ) -> int:
        """Back off and reconnect after a transient runtime error, returning the updated retry count.

        Called by `request_submission` and `run_unstructured_turn` using `TRANSIENT_TURN_RETRY_LIMIT`
        so network recovery stays independent of `--max-attempts`. Fails fast on quota/auth
        exhaustion, shutdown, closed runtimes, or when `reconnect()` reports no saved conversation.

        Recovery flow:
            classify_turn_error --> quota/auth or attempt > limit --> mark FAILED & raise
                                --> backoff sleep --> runtime healthy?
                                    +-- Yes --> return `attempt` (caller resends)
                                    +-- No  --> `reconnect()`
                                        +-- True  --> state READY --> return `attempt`
                                        +-- False --> mark FAILED & raise immediately
                                        +-- transient error --> reclassify & retry until limit
        """
        label = (
            f"{self.get_full_name()} ({self.agent_runtime.agent_config.model})"
            if self.agent_runtime.agent_config.model
            else self.get_full_name()
        )
        while True:
            if self.base_workflow.shutting_down or self.state in (AgentState.RETIRED, AgentState.FAILED):
                raise error
            typed_error, base_delay = classify_turn_error(
                label, error, model_verified=self.model_verified
            )
            if (
                isinstance(typed_error, (AgentQuotaExhaustedError, AgentNonRetryableTurnError))
                or attempt > limit
            ):
                if isinstance(typed_error, AgentQuotaExhaustedError):
                    typed_error.agent = self
                await self.set_state(AgentState.FAILED)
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
                return attempt
            logger.info("{} control channel disconnected; reconnecting saved conversation", self.get_full_name())
            try:
                reconnected = await self.agent_runtime.reconnect(initial_state=AgentState.READY.value)
            except TURN_RUNTIME_EXCEPTIONS as reconnect_error:
                if (
                    self.base_workflow.shutting_down
                    or self.state in (AgentState.RETIRED, AgentState.FAILED)
                    or self.agent_runtime.closed
                ):
                    raise reconnect_error from error
                logger.warning("{} reconnect attempt failed: {}", self.get_full_name(), reconnect_error)
                error = reconnect_error
                attempt += 1
                continue
            if not reconnected:
                await self.set_state(AgentState.FAILED)
                raise typed_error from error
            self.state = AgentState.READY
            return attempt

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
    ) -> None:
        """Prepend unread inbox messages, arm `expected_tool_calls`, and dispatch `message`.

        Called by `request_submission`, unstructured role steps (`study_framework`), and
        live task-revision steering (`DefaultWorkflow.update_task_to_agents`).

        Delivery flow:
            wait_for_operator_turn() --> arm StepToolCalls tracker --> drain inbox
                                     --> agent_runtime.send_message(mode="queue" | "steer")
                                         +-- send error --> restore drained inbox messages --> raise
                                         +-- queued     --> set_state(RUNNING)
        """
        if mode == "queue":
            await self.agent_runtime.wait_for_operator_turn()
        if self.state in (AgentState.RETIRED, AgentState.FAILED):
            raise RuntimeError(f"{self.agent_name} is {self.state.value} and cannot receive workflow prompts.")
        if mode == "steer" and self.state != AgentState.RUNNING:
            raise RuntimeError(f"{self.agent_name} is not running a workflow turn (`{self.state.value}`).")

        previous_step_tool_calls = self.step_tool_calls
        if mode == "queue":
            self.agent_runtime.reset_step_completion()
        if expected_tool_calls is not None:
            attempt_number = 1
            if (
                previous_step_tool_calls is not None
                and previous_step_tool_calls.expected == expected_tool_calls
            ):
                if previous_step_tool_calls.outcome == "not_submitted":
                    attempt_number = previous_step_tool_calls.attempt_number + 1
                elif previous_step_tool_calls.outcome == "interrupted":
                    attempt_number = previous_step_tool_calls.attempt_number
            self.step_tool_calls = StepToolCalls(
                expected_tool_calls,
                attempt_number,
                completion_check=completion_check,
            )
        elif (
            mode == "queue"
            and previous_step_tool_calls is not None
            and previous_step_tool_calls.outcome is not None
        ):
            self.step_tool_calls = None

        pending = self.take_inbox()
        if mode == "queue":
            self.last_dispatched_inbox = pending
        try:
            if pending:
                now = datetime.now(UTC).astimezone().isoformat(sep=" ", timespec="seconds")
                inbox_json = json.dumps(pending, ensure_ascii=False)
                message = f"Workflow notices:\n{inbox_json}\n\n[Current time: {now}]\n{message}"
            await self.agent_runtime.send_message(message, mode=mode)
        except BaseException:
            # Restore step tracking and prepend unsent inbox items ahead of newer arrivals.
            self.step_tool_calls = previous_step_tool_calls
            if mode == "queue":
                self.last_dispatched_inbox = []
            self.inbox[:0] = pending
            raise

        if mode == "queue" and self.state in (
            AgentState.READY,
            AgentState.QUEUED,
            AgentState.SLEEPING,
            AgentState.PAUSED,
        ):
            await self.set_state(AgentState.RUNNING)

    def restore_dispatched_inbox(self) -> None:
        """Re-prepend `last_dispatched_inbox` when a buffered runtime dropped a prompt pre-turn."""
        pending, self.last_dispatched_inbox = self.last_dispatched_inbox, []
        if pending:
            self.inbox[:0] = pending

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
        linger_settler = asyncio.create_task(
            self.agent_runtime.settle_lingering_completed_turn()
        )
        try:
            await self.agent_runtime.wait_for_settle()
        finally:
            for helper in (watcher, linger_settler):
                helper.cancel()
                with suppress(asyncio.CancelledError):
                    await helper
            for deferred_notice in self.agent_runtime.drain_unconsumed_steers():
                self.add_to_inbox(deferred_notice)
        if self.state == AgentState.RUNNING:
            await self.set_state(AgentState.SLEEPING)

    def require_tool_submission(self, tool_name: str, *, allow_multiple: bool = False) -> None:
        """Guard a role MCP tool so it succeeds only during the step that requested it."""
        from mcp.server.mcpserver.exceptions import ToolError

        calls = self.active_step_calls
        if calls is None or tool_name not in calls.expected.tools:
            raise ToolError(f"The current step is not requesting {tool_name}.")
        if not allow_multiple and (
            tool_name in calls.successful_tools or calls.has_expected_tool_calls()
        ):
            raise ToolError("The submission for this step has already been accepted.")

    # ------------------------------------------------------------------
    # Agent lifecycle transitions (`set_state`, `reset_conversation`, `close`)
    # ------------------------------------------------------------------

    async def set_state(self, state: AgentState) -> None:
        """Transition `self.state` and update the agent's status badge in the terminal sidebar."""
        if self.state != state:
            self.state = state
            self.base_workflow.publish_agent_states()
            await self.agent_runtime.publish_agent_state_to_pane(state.value)

    def promote_paused_entry_state(self) -> None:
        """Promote a standby `PAUSED` entry agent to `READY` when its interactive CLI wakes."""
        if self.state == AgentState.PAUSED:
            self.state = AgentState.READY
            self.base_workflow.publish_agent_states()

    def latest_prompt_tokens(self) -> int:
        """Return the active native conversation's latest single-call prompt size in tokens, or `0`."""
        from forersi.agent_runtimes.usage import latest_member_prompt_tokens

        return latest_member_prompt_tokens(
            self.base_workflow.session_directory,
            self.workgroup.workgroup_name,
            self.agent_name,
            self.agent_runtime.harness_name,
        )

    async def reset_conversation(self) -> bool:
        """Archive and reset this member's native conversation at a clean unit-of-work boundary."""
        self.pending_tool_refresh = False
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or self.agent_runtime.is_entry_pane
            or self.agent_runtime.closed
        ):
            return False
        reset = await self.agent_runtime.reset_conversation()
        if reset:
            self.base_workflow.publish_agent_states()
        return reset

    async def stash_conversation(self, scope: str) -> bool:
        """Park this member's active native conversation under `scope` for later in-node resume."""
        self.pending_tool_refresh = False
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or self.agent_runtime.is_entry_pane
            or self.agent_runtime.closed
        ):
            return False
        stashed = await self.agent_runtime.stash_conversation(scope)
        if stashed:
            self.base_workflow.publish_agent_states()
        return stashed

    async def activate_conversation(self, scope: str) -> bool:
        """Restore a stashed native conversation for `scope`, rotating cleanly if bloated."""
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or self.agent_runtime.is_entry_pane
            or self.agent_runtime.closed
        ):
            return False
        activated = await self.agent_runtime.activate_conversation(scope)
        if not activated:
            return False
        if await self.reset_conversation_if_bloated(
            max_prompt_tokens=self.CONTINUOUS_CONVERSATION_RESET_TOKENS,
            continuous=True,
        ):
            return False
        self.base_workflow.publish_agent_states()
        return True

    def release_stashed_conversation(self, scope: str) -> None:
        """Release any stashed handle for `scope` while retaining historical transcripts."""
        if not self.agent_runtime.closed:
            self.agent_runtime.release_stashed_conversation(scope)

    async def reset_conversation_if_bloated(
        self,
        *,
        max_prompt_tokens: int = DEFAULT_CONVERSATION_RESET_TOKENS,
        continuous: bool = False,
    ) -> bool:
        """Archive and reset this member's native conversation at a clean boundary when bloated.

        Called between completed exploration rounds and drained experiment waves so stale
        multi-hundred-thousand-token transcripts do not accumulate across independent units of work
        while preserving `self.inbox` and cumulative session usage. Also rotates cleanly when
        hot-mounted `extra_role_tools` require native CLI `tools/list` re-discovery.
        """
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or self.agent_runtime.is_entry_pane
            or self.agent_runtime.closed
        ):
            self.pending_tool_refresh = False
            return False
        if self.pending_tool_refresh:
            reset = await self.reset_conversation()
            if reset:
                logger.info(
                    "{} reset native conversation at clean boundary to refresh hot-mounted MCP tools",
                    self.get_full_name(),
                )
            return reset
        custom_limit = self.base_workflow.role_conversation_reset_tokens(
            self.role_name, continuous=continuous
        )
        effective_limit = (
            custom_limit
            if isinstance(custom_limit, int)
            and not isinstance(custom_limit, bool)
            and custom_limit > 0
            else max_prompt_tokens
        )
        prompt_tokens = self.latest_prompt_tokens()
        if prompt_tokens < effective_limit:
            return False
        reset = await self.reset_conversation()
        if reset:
            logger.info(
                "{} reset native conversation at clean boundary (prior prompt={} tokens, limit={})",
                self.get_full_name(),
                prompt_tokens,
                effective_limit,
            )
        return reset

    async def park_in_place(self) -> None:
        """Retire the agent from active scheduling while keeping its terminal pane open.

        Moves the agent's quota reservation into `AgentScheduler.dormant_agents` and marks it
        `RETIRED` so workflow turns and peer messages skip it, while leaving the native CLI pane
        live for operator inspection, direct chat, or later reactivation.
        """
        self.step_tool_calls = None
        self.active_step_name = None
        await self.agent_scheduler.park_agent(self)
        await self.set_state(AgentState.RETIRED)

    async def close(self) -> None:
        """Retire or pause the agent, close its native runtime, and release its scheduler slot."""
        self.step_tool_calls = None
        fast = self.base_workflow.shutting_down
        pausing = fast and bool(self.base_workflow.stop_reason)
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self.agent_scheduler.release, self)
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

    def add_to_inbox(
        self,
        message: str,
        *,
        sender: "BaseAgent | None" = None,
    ) -> None:
        """Append a workflow or Watchdog escalation notice without interrupting an active turn."""
        self.inbox.append(
            {
                "sender": "workflow" if sender is None else sender.get_full_name(),
                "message": message,
            }
        )
        self.on_inbox_message(sender=sender)

    def on_inbox_message(self, *, sender: "BaseAgent | None") -> None:
        """Hook invoked whenever a workflow or escalation notice is queued in `self.inbox`."""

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


def classify_turn_error(
    agent_label: str,
    error: BaseException,
    *,
    model_verified: bool = False,
) -> tuple[AgentTurnError, float]:
    """Classify a native runtime failure into `(typed_error, base_backoff_seconds)`.

    Error taxonomy:
      1. `AgentQuotaExhaustedError` (`0.0s`): billing/credits/plan capacity or auth (`401`/`402`),
         excluding per-minute/per-second burst rate limits.
      2. `AgentNonRetryableTurnError` (`0.0s`): operator cancellation, interactive prompt block,
         context/token-budget overflow, safety/recitation stop, missing conversation/thread ID,
         or explicit invalid/unknown model error before `model_verified` is established.
      3. `AgentTransientTurnError` (`5.0s` base): upstream `404 Requested entity was not found`,
         `408`/`429`/`500`/`502`/`503`/`504`/`529`, overload, or burst `RESOURCE_EXHAUSTED`.
      4. `AgentTransientTurnError` (`2.0s` base): local socket, IPC, or stream transport glitches.
    """
    if isinstance(error, AgentQuotaExhaustedError):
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
            AgentQuotaExhaustedError(f"Model quota or billing limit reached on {agent_label}: {detail}"),
            0.0,
        )
    if AUTH_EXPIRED_RE.search(detail):
        return (
            AgentQuotaExhaustedError(f"Authentication expired or rejected on {agent_label}: {detail}"),
            0.0,
        )
    if NON_RETRYABLE_TURN_RE.search(detail) or (
        not model_verified and INVALID_MODEL_RE.search(detail)
    ):
        return AgentNonRetryableTurnError(f"{agent_label} turn aborted: {detail}"), 0.0
    base_delay = 5.0 if UPSTREAM_TRANSIENT_RE.search(detail) else 2.0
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
    use `native_session_id` with native CLI peer messaging when supported, or `include_retired=true` for parked members.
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
