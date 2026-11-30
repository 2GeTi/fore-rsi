# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base agent role class managing step-scoped MCP submissions, turn lifecycles, and peer mail."""

import asyncio
import json
import time
from collections.abc import Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import wraps
from typing import TYPE_CHECKING, ClassVar, Literal, TypedDict

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.agent_runtimes import (
    AgentTool,
    create_agent_runtime,
    get_agent_runtime_class,
)
from fore_rsi.agent_runtimes.base_runtime import MessageDeliveryMode, RuntimeForkSource
from fore_rsi.config import AgentConfig
from fore_rsi.utils.terminal import run_terminal
from fore_rsi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow
    from fore_rsi.workflow_runtimes.workgroup import Workgroup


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
    """Unread peer or workflow message queued for delivery on an agent's inbox."""

    sender: str
    received_at: str
    message: str
    request_reply: bool


@dataclass(frozen=True)
class ForkSnapshot:
    """Immutable conversation checkpoint captured from a settled `BaseAgent`."""

    role: type["BaseAgent"]
    runtime_source: RuntimeForkSource

    def is_available(self) -> bool:
        """Return whether the underlying backend snapshot still exists on disk or in its index."""
        runtime_class = get_agent_runtime_class(self.runtime_source.harness_name)
        return runtime_class.has_fork_snapshot(
            self.runtime_source.workflow_directory, self.runtime_source.identifier
        )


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


@dataclass
class StepToolCalls:
    """Track accepted tool calls and `ToolError` rejections during one attempt of a workflow step."""

    expected: ExpectedToolCalls
    attempt_number: int
    successful_tools: set[str] = field(default_factory=set)
    outcome: ToolSubmissionStatus | None = None
    tool_errors: list[tuple[str, str]] = field(default_factory=list)

    def has_expected_tool_calls(self) -> bool:
        """Return whether `successful_tools` satisfies `expected`."""
        if self.expected.require_all:
            return self.expected.tools <= self.successful_tools
        return not self.expected.tools.isdisjoint(self.successful_tools)


class BaseAgent:
    """Base class for workflow agent roles backed by a native CLI runtime (`AgentRuntime`).

    Subclasses set `role_name`, bind role-specific MCP tools with `register_agent_tool`,
    assign `self.system_prompt` in `__init__`, and drive structured turns via
    `request_submission()` or `send_message()`. Every agent automatically receives three
    team communication tools (`list_team_members`, `send_team_message`, `read_team_messages`).
    """

    role_name: ClassVar[str]
    TURN_WAIT_LOG_INTERVAL_SECONDS: ClassVar[float] = 300.0

    def __init__(
        self,
        agent_name: str,
        workgroup: "Workgroup",
        agent_config: AgentConfig,
        *,
        workflow: "BaseWorkflow",
        tools: Sequence[AgentTool] = (),
    ) -> None:
        """Construct the agent and register its peer-messaging and observed role MCP tools."""
        self.agent_name = agent_name
        self.workgroup = workgroup
        self.base_workflow = workflow
        self.agent_scheduler = workflow.agent_scheduler
        self.workflow_config = workflow.config
        self.system_prompt: str | None = None
        self.state = AgentState.READY
        self.inbox: list[InboxMessage] = []
        self.step_tool_calls: StepToolCalls | None = None
        self.agent_runtime = create_agent_runtime(
            agent_config,
            workflow_directory=workflow.session_directory,
            workgroup_name=workgroup.workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=workflow.tool_mcp_host,
            tools=[
                self.list_team_members,
                self.send_team_message,
                self.read_team_messages,
                *(self.observe_tool_submission(tool) for tool in tools),
            ],
        )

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
    ) -> bool:
        """Dispatch `prompt` and wait until `expected` MCP tool calls succeed or attempts run out.

        Called by role methods (`propose_direction`, `explore_item`, `run_experiment`, etc.).
        Pass `retry_prompt` when a missing report must be collected without repeating side effects.

        Step submission loop:
            attempt = 1 .. min(workflow.max_attempts, max_attempts)
                --> send_message(prompt, expected_tool_calls=expected)
                --> wait_for_settle()
                --> tool_submission_status()
                    +-- "submitted"        --> return True
                    +-- "not_submitted"    --> switch to retry_prompt (if given) --> next attempt
                    +-- "exceed_limit_try" --> return False
        """
        limit = self.workflow_config.max_attempts
        if max_attempts is not None:
            limit = min(limit, max_attempts)
        if limit <= 0:
            return False

        started = time.monotonic()
        status: ToolSubmissionStatus = "not_submitted"
        while status == "not_submitted":
            attempt_started = time.monotonic()
            try:
                await self.send_message(prompt, expected_tool_calls=expected)
                await self.wait_for_settle()
            except BaseException:
                # Disarm expected tools immediately on cancellation so a late native call cannot
                # mutate workflow state after the caller releases its checkout or assignment.
                if self.step_tool_calls is not None and self.step_tool_calls.expected is expected:
                    self.step_tool_calls = None
                raise

            status = self.tool_submission_status(max_attempts=limit)
            self.log_step_attempt(
                expected,
                status=status,
                limit=limit,
                attempt_elapsed=time.monotonic() - attempt_started,
                total_elapsed=time.monotonic() - started,
            )
            if retry_prompt is not None:
                prompt = retry_prompt
        return status == "submitted"

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        expected_tool_calls: ExpectedToolCalls | None = None,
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
        await self.agent_runtime.wait_for_operator_turn()
        if self.state in (AgentState.RETIRED, AgentState.FAILED):
            raise RuntimeError(f"{self.agent_name} is {self.state.value} and cannot receive workflow prompts.")

        previous_step_tool_calls = self.step_tool_calls
        if expected_tool_calls is not None:
            attempt_number = 1
            if (
                previous_step_tool_calls is not None
                and previous_step_tool_calls.outcome == "not_submitted"
                and previous_step_tool_calls.expected == expected_tool_calls
            ):
                attempt_number = previous_step_tool_calls.attempt_number + 1
            self.step_tool_calls = StepToolCalls(expected_tool_calls, attempt_number)
        elif (
            mode == "queue"
            and previous_step_tool_calls is not None
            and previous_step_tool_calls.outcome is not None
        ):
            self.step_tool_calls = None

        pending = self.take_inbox()
        try:
            if pending:
                now = datetime.now(UTC).astimezone().isoformat(sep=" ", timespec="seconds")
                inbox_json = json.dumps(pending, ensure_ascii=False)
                message = f"Unread messages:\n{inbox_json}\n\n[Current time: {now}]\n{message}"
            await self.agent_runtime.send_message(message, mode=mode)
        except BaseException:
            # Restore step tracking and prepend unsent inbox items ahead of newer arrivals.
            self.step_tool_calls = previous_step_tool_calls
            self.inbox[:0] = pending
            if any(entry["request_reply"] for entry in pending):
                self.on_reply_requested()
            raise

        if mode == "queue" and self.state in (
            AgentState.READY,
            AgentState.QUEUED,
            AgentState.SLEEPING,
            AgentState.PAUSED,
        ):
            await self.set_state(AgentState.RUNNING)

    async def wait_for_settle(self) -> None:
        """Wait for the active native turn to complete, emitting heartbeat logs on long turns."""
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
                    step=calls.expected.step if calls else "unscoped",
                    attempt=calls.attempt_number if calls else "-",
                    elapsed=time.monotonic() - started,
                    submitted=submitted,
                )

        watcher = asyncio.create_task(log_pending_turn())
        try:
            await self.agent_runtime.wait_for_settle()
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
        if self.state == AgentState.RUNNING:
            await self.set_state(AgentState.SLEEPING)

    def require_tool_submission(self, tool_name: str) -> None:
        """Guard a role MCP tool so it succeeds only once during the step that requested it."""
        calls = self.active_step_calls
        if calls is None or tool_name not in calls.expected.tools:
            raise ToolError(f"The current step is not requesting {tool_name}.")
        if tool_name in calls.successful_tools or calls.has_expected_tool_calls():
            raise ToolError("The submission for this step has already been accepted.")

    # ------------------------------------------------------------------
    # Agent lifecycle transitions (`set_state`, `snapshot_fork_source`, `close`)
    # ------------------------------------------------------------------

    async def set_state(self, state: AgentState) -> None:
        """Transition `self.state` and update the agent's status badge in the terminal sidebar."""
        if self.state != state:
            self.state = state
            await self.agent_runtime.publish_agent_state_to_pane(state.value)

    async def snapshot_fork_source(self) -> ForkSnapshot:
        """Capture an immutable `ForkSnapshot` at a settled turn boundary while keeping `self` active.

        Called by workflows after an agent completes shared study or baseline turns (or when
        reopening a saved conversation at `READY`) so peer workgroups can fork that context
        while this agent continues working in its own pane.
        """
        settled = self.state == AgentState.SLEEPING or (
            self.state == AgentState.READY and self.agent_runtime.has_saved_conversation()
        )
        if not settled:
            raise RuntimeError("Wait for the agent's turn to settle before snapshotting its conversation.")
        runtime_source = await self.agent_runtime.snapshot_fork_source()
        return ForkSnapshot(role=type(self), runtime_source=runtime_source)

    async def close(self) -> None:
        """Retire the agent, close its native runtime, and release its scheduler slot."""
        self.step_tool_calls = None
        fast = self.base_workflow.shutting_down
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self.agent_scheduler.release, self)
            cleanup.push_async_callback(self.agent_runtime.close, fast=fast)
            if not fast:
                await self.set_state(AgentState.RETIRED)
            else:
                self.state = AgentState.RETIRED

    def get_full_name(self) -> str:
        """Return the agent's workgroup-qualified address (`workgroup_name/agent_name`)."""
        return f"{self.workgroup.workgroup_name}/{self.agent_name}"

    # ------------------------------------------------------------------
    # Peer messaging MCP tools and inbox management
    # ------------------------------------------------------------------

    async def list_team_members(self) -> dict[str, object]:
        """List reachable teammates in this workflow and return your own `workgroup/agent` name."""
        teammates = await self.live_teammates()
        return {
            "your_name": self.get_full_name(),
            "members": [
                {
                    "name": name,
                    "session_name": member.agent_runtime.session_display_name,
                    "role": member.role_name,
                    "state": member.state.value,
                }
                for name, member in teammates.items()
            ],
        }

    async def send_team_message(
        self,
        recipient: RequiredText,
        message: RequiredText,
        request_reply: bool = False,
    ) -> dict[str, str]:
        """Queue a message for a teammate listed by `list_team_members`.

        Set `request_reply=True` only when you need an answer. The recipient receives queued
        messages via `read_team_messages` or at the start of its next workflow prompt.
        """
        teammates = await self.live_teammates()
        member = teammates.get(recipient)
        if member is None:
            raise ToolError(
                f"No reachable teammate named {recipient!r}. Use list_team_members for current names."
            )
        member.add_to_inbox(message, sender=self, request_reply=request_reply)
        return {"queued_for": recipient}

    async def read_team_messages(self) -> dict[str, list[InboxMessage]]:
        """Drain and return unread peer and workflow messages from your inbox."""
        if not self.accepts_team_messages:
            raise ToolError("This session is not an active team member.")
        return {"messages": self.take_inbox()}

    @property
    def accepts_team_messages(self) -> bool:
        """Return whether this agent owns an active or standby working session."""
        return (
            self in self.agent_scheduler.active_agents
            and self.state in (
                AgentState.READY,
                AgentState.RUNNING,
                AgentState.SLEEPING,
                AgentState.PAUSED,
            )
        )

    async def live_teammates(self) -> dict[str, "BaseAgent"]:
        """Cross-check active scheduler members against live panes in the terminal session."""
        result = await run_terminal(
            ["agent", "list"],
            self.agent_runtime.terminal_session_name,
            capture_output=True,
        )
        live = {
            (native["terminal_id"], native.get("agent"))
            for native in json.loads(result.stdout)["result"]["agents"]
            if native.get("interactive_ready") and native.get("name") == native["terminal_id"]
        }
        # Recheck sender status after awaiting `fore-rsi-terminal agent list`.
        if not self.accepts_team_messages:
            raise ToolError("This session is not an active team member.")
        return {
            member.get_full_name(): member
            for member in self.agent_scheduler.active_agents
            if member is not self
            and member.accepts_team_messages
            and (member.agent_runtime.terminal_id, member.agent_runtime.harness_name) in live
        }

    def add_to_inbox(
        self,
        message: str,
        *,
        sender: "BaseAgent | None" = None,
        request_reply: bool = False,
    ) -> None:
        """Append a peer message or workflow notice (`sender=None`) without interrupting a turn."""
        self.inbox.append(
            {
                "sender": "workflow" if sender is None else sender.get_full_name(),
                "received_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "message": message,
                "request_reply": request_reply,
            }
        )
        if request_reply:
            self.on_reply_requested()

    @property
    def has_reply_request(self) -> bool:
        """Return whether any unread inbox message has `request_reply=True`."""
        return any(entry["request_reply"] for entry in self.inbox)

    def on_reply_requested(self) -> None:
        """Hook invoked when a peer message with `request_reply=True` arrives."""

    def take_inbox(self) -> list[InboxMessage]:
        """Atomically drain and return all currently queued inbox messages."""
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
        """Evaluate and latch the tool-submission outcome after a native turn settles."""
        calls = self.step_tool_calls
        if calls is None:
            raise RuntimeError("The settled step did not declare its expected tool calls.")
        if calls.outcome is None:
            if calls.has_expected_tool_calls():
                calls.outcome = "submitted"
            elif calls.attempt_number >= max_attempts:
                calls.outcome = "exceed_limit_try"
            else:
                calls.outcome = "not_submitted"
        return calls.outcome

    def observe_tool_submission(self, tool: AgentTool) -> AgentTool:
        """Wrap `tool` to record accepted submissions and `ToolError` rejections per step attempt."""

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
            if (
                step_tool_calls is not None
                and step_tool_calls.outcome is None
                and tool.__name__ in step_tool_calls.expected.tools
            ):
                step_tool_calls.successful_tools.add(tool.__name__)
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
