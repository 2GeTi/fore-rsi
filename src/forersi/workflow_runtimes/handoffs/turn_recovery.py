# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Agent turn error recovery, in-place OAuth/quota failover, and first-lap overlay rollback.

Owns the recovery state machine behind `BaseAgent.execute_locked_submission` plus the single
transactional primitive (`rebind_member_credentials_in_place`) shared across in-place quota
failover, expired-auth profile rotation, and `resolve_workflow_quota_exhaustion`.

Turn recovery flow:
    runtime error in `execute_locked_submission`
      +-- tool already submitted    --> latch submission, rotate expired auth / failover quota,
      |                                 reconnect if unhealthy, return `already_completed=True`
      +-- active `preempt_and_steer` --> preserve conversation ID, continue with direct steer note
      +-- missing native session    --> archive or purge once, retry clean Turn 1
      +-- `_recover_after_turn_error`
          +-- expired auth (`401`)  --> mark whole-account `*`, fail over to backup (rollback `*` if none)
          +-- quota exhausted       --> reload mid-turn creds or fail over in place; else `QUOTA_EXHAUSTED`
          +-- context overflow      --> bounded `reset_conversation` + `Turn1Briefing(kind="overflow")`
          +-- local non-retryable   --> single in-place archive/purge self-heal + retry Turn 1
          +-- transient / timeout   --> jittered exponential backoff; late-start `PromptStartTimeout`
                                        resumes without purging, else reconnect and retry
"""

from __future__ import annotations

import asyncio
import random
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    clear_profile_quota_exhaustion,
    failover_member_oauth_profile,
    is_session_auth_expired_error,
    record_profile_quota_exhausted,
)
from forersi.agent_runtimes.pane_state import PromptStartTimeout
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.handoffs.briefing import (
    clear_pending_turn1_briefing,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.turn_anchoring import commit_delivered_operator_intent
from forersi.workflow_runtimes.handoffs.turn_errors import (
    INVALID_API_KEY_RE,
    TRANSIENT_CONTINUATION_PROMPT,
    TURN_RUNTIME_EXCEPTIONS,
    AgentContextOverflowError,
    AgentKickedTurnError,
    AgentNonRetryableTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    classify_turn_error,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    is_missing_native_session_error,
    is_preempt_interruption_error,
)
from forersi.workflow_runtimes.state_graph import (
    ExpectedToolCalls,
    InboxMessage,
    StepToolCalls,
    coalesce_inbox_messages,
    format_direct_speaker_note,
)
from forersi.workflow_runtimes.types import AgentState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "TurnAttemptLoopState",
    "TurnWallClockTimeoutError",
    "handle_submission_turn_error",
    "rebind_member_credentials_in_place",
    "try_rollback_first_lap_overlay_on_fault",
    "try_self_heal_local_submission_fault",
    "try_switch_quota_exhausted_account_in_place",
]


class TurnWallClockTimeoutError(TimeoutError):
    """Raised when a turn attempt exceeds its unattended wall-clock `turn_timeout_seconds`."""


@dataclass(slots=True)
class TurnAttemptLoopState:
    """Mutable per-step retry and recovery state threaded across `execute_locked_submission`."""

    effective_limit: int
    active_prompt: str
    settled_prompt_after_turn: str
    prompt_accepted: bool = False
    transient_failures: int = 0
    credential_recovery_attempts: int = 0
    failed_profile_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    sent_this_attempt: bool = False
    overflow_recoveries: int = 0
    missing_session_recoveries: int = 0
    local_self_heals: int = 0
    dispatched_inbox_for_overflow: list[InboxMessage] = field(default_factory=list)

    def reset_turn_recovery_counters(self) -> None:
        """Reset transient and credential-recovery counters after a turn settles cleanly."""
        self.transient_failures = 0
        self.credential_recovery_attempts = 0
        self.failed_profile_counts.clear()


# ------------------------------------------------------------------
# Public recovery entry points and in-place credential rebinding
# ------------------------------------------------------------------


async def rebind_member_credentials_in_place(
    agent: BaseAgent,
    *,
    fail_fast: bool = True,
    ready_if_idle: bool = False,
    publish_states: bool = True,
) -> bool:
    """Purge any unsettled Turn-1 shell and hot-reload credentials on `agent` in one transaction.

    Called by `try_switch_quota_exhausted_account_in_place`, `_try_rotate_expired_auth_profile`,
    and `resolve_workflow_quota_exhaustion`. Preserves live multi-turn native conversation IDs
    while discarding zero-progress Turn-1 error stubs before rebinding the new OAuth profile.

    Failure invariants:
        - When `fail_fast=True`, any runtime error or rejected reload returns `False` immediately
          without falsely clearing `auth_required` or publishing a healthy state.
        - When `fail_fast=False`, best-effort reload also absorbs `ValueError`, logs debug
          diagnostics, and still clears stale observation state when no substantive work or saved
          conversation exists.
    """
    caught_errors = (
        TURN_RUNTIME_EXCEPTIONS if fail_fast else (*TURN_RUNTIME_EXCEPTIONS, ValueError)
    )
    had_substantive_work = await asyncio.to_thread(agent.has_substantive_work_history)
    runtime = agent.agent_runtime
    if not had_substantive_work:
        try:
            async with agent.sync_runtime_system_prompt_across_reset():
                await runtime.discard_unsettled_conversation(rebind_entry_pane=True)
        except caught_errors as exc:
            if fail_fast:
                return False
            logger.debug(
                "Failed to discard unsettled conversation during in-place credential reload for {}: {}",
                agent.get_full_name(),
                exc,
            )
    if had_substantive_work or runtime.dormant or runtime.has_pending_credential_reload():
        runtime.profile_reload_pending = True
        try:
            reloaded = await runtime.try_reload_mid_turn_credentials()
        except caught_errors as exc:
            if fail_fast:
                return False
            logger.debug(
                "Failed to reload mid-turn credentials for {}: {}",
                agent.get_full_name(),
                exc,
            )
        else:
            if fail_fast and not reloaded:
                return False
    agent.base_workflow.set_harness_auth_required(runtime.harness_name, False)
    if not had_substantive_work or not runtime.has_saved_conversation():
        agent.clear_prompt_observation_state()
    if ready_if_idle and agent.state != AgentState.RUNNING:
        agent.state = AgentState.READY
    if publish_states:
        agent.base_workflow.publish_agent_states()
    return True


async def try_switch_quota_exhausted_account_in_place(agent: BaseAgent, reason: str) -> bool:
    """Cool the exhausted account bucket and switch `agent` in place onto another healthy account.

    Called by `handle_submission_turn_error`, `_recover_after_turn_error`, and
    `BaseAgent.send_message`. Preserves `agent.agent_name` across all four CLI backends and keeps
    multi-turn native conversation IDs intact while purging zero-progress Turn-1 error shells.
    """
    if (
        agent.base_workflow.shutting_down
        or agent.agent_runtime.closed
        or agent.state in (AgentState.RETIRED, AgentState.FAILED)
    ):
        return False
    target_profile_id = await agent.agent_scheduler.try_failover_member_account_in_place(
        agent,
        reason=reason,
    )
    attached_parent = getattr(agent.base_workflow, "attached_parent", None)
    if attached_parent is not None:
        await attached_parent.agent_scheduler.sync_exhaustion_from(agent.agent_scheduler)
    if target_profile_id is None:
        return False
    return await rebind_member_credentials_in_place(
        agent,
        fail_fast=True,
        ready_if_idle=False,
        publish_states=True,
    )


async def handle_submission_turn_error(
    agent: BaseAgent,
    error: BaseException,
    *,
    initial_prompt: str,
    loop_state: TurnAttemptLoopState,
    expected: ExpectedToolCalls | None,
    step_label: str = "",
    is_step_complete: Callable[[], bool] | None,
    post_turn_check: Callable[[], Awaitable[None]] | None,
    had_saved_conversation: bool,
    active_generation: int = 0,
) -> bool:
    """Recover from a runtime error during `execute_locked_submission`, mutating `loop_state` in place.

    Called by `BaseAgent.execute_locked_submission` inside `foreground_turn_lock`. Returns `True`
    when the expected step tool had already settled cleanly before the transport or quota fault so
    the caller can return immediately; returns `False` after preparing `loop_state` for the next
    attempt, or raises the classified `AgentTurnError` when recovery cannot continue.
    """
    eff_step = expected.step if expected is not None else (step_label or "study")
    calls = agent.step_tool_calls if expected is not None else None
    if (
        expected is not None
        and loop_state.sent_this_attempt
        and calls is not None
        and calls.outcome is None
        and calls.expected is expected
        and post_turn_check is not None
    ):
        await post_turn_check()
    if (
        expected is not None
        and loop_state.sent_this_attempt
        and calls is not None
        and calls.outcome is None
        and calls.expected is expected
        and (calls.is_step_complete() or (is_step_complete is not None and is_step_complete()))
    ):
        await _settle_post_submission_fault(agent, calls=calls, error=error)
        loop_state.sent_this_attempt = False
        return True

    if await _try_continue_after_preempt_interruption(
        agent,
        error,
        initial_prompt=initial_prompt,
        loop_state=loop_state,
        expected=expected,
        calls=calls,
        eff_step=eff_step,
        active_generation=active_generation,
    ):
        return False

    if await _try_recover_missing_native_session(
        agent,
        error,
        recoveries=loop_state.missing_session_recoveries,
        had_saved_conversation=(
            had_saved_conversation or agent.agent_runtime.has_saved_conversation()
        ),
        step=eff_step,
    ):
        _mark_calls_interrupted(calls, expected, sent_this_attempt=loop_state.sent_this_attempt)
        _restore_overflow_inbox(agent, loop_state.dispatched_inbox_for_overflow)
        loop_state.transient_failures = 0
        loop_state.missing_session_recoveries += 1
        loop_state.sent_this_attempt = False
        loop_state.prompt_accepted = False
        loop_state.active_prompt = initial_prompt
        loop_state.settled_prompt_after_turn = initial_prompt
        return False

    is_wall_clock_timeout = isinstance(error, TurnWallClockTimeoutError)
    if is_wall_clock_timeout:
        _restore_overflow_inbox(agent, loop_state.dispatched_inbox_for_overflow)
    retry_limit = (
        agent.turn_timeout_retry_limit
        if is_wall_clock_timeout
        else agent.TRANSIENT_TURN_RETRY_LIMIT
    )
    try:
        transient_failures, resume = await _recover_after_turn_error(
            agent,
            error,
            attempt=loop_state.transient_failures + 1,
            limit=retry_limit,
            step=eff_step,
            loop_state=loop_state,
        )
    except AgentContextOverflowError as overflow_error:
        _mark_calls_interrupted(calls, expected, sent_this_attempt=loop_state.sent_this_attempt)
        _restore_overflow_inbox(agent, loop_state.dispatched_inbox_for_overflow)
        if await _try_recover_context_overflow(
            agent,
            overflow_error,
            recoveries=loop_state.overflow_recoveries,
            step=eff_step,
        ):
            loop_state.transient_failures = 0
            loop_state.overflow_recoveries += 1
            loop_state.sent_this_attempt = False
            loop_state.prompt_accepted = False
            loop_state.active_prompt = initial_prompt
            loop_state.settled_prompt_after_turn = initial_prompt
            return False
        raise
    except AgentNonRetryableTurnError as non_retryable_err:
        if is_conversation_local_turn_fault(
            non_retryable_err,
            model_verified=agent.ensure_model_verified_from_history(),
        ):
            _restore_overflow_inbox(agent, loop_state.dispatched_inbox_for_overflow)
            if await try_self_heal_local_submission_fault(
                agent,
                reason=f"local_turn_abort:{eff_step}",
                recoveries=loop_state.local_self_heals,
                step=eff_step,
                error=non_retryable_err,
            ):
                if expected is not None:
                    agent.step_tool_calls = None
                loop_state.transient_failures = 0
                loop_state.local_self_heals += 1
                loop_state.sent_this_attempt = False
                loop_state.prompt_accepted = False
                loop_state.active_prompt = initial_prompt
                loop_state.settled_prompt_after_turn = initial_prompt
                return False
        raise

    loop_state.transient_failures = transient_failures
    if loop_state.sent_this_attempt and resume:
        return False

    _mark_calls_interrupted(calls, expected, sent_this_attempt=loop_state.sent_this_attempt)
    if loop_state.sent_this_attempt and agent.agent_runtime.last_prompt_accepted:
        loop_state.prompt_accepted = True
    has_saved_after = agent.agent_runtime.has_saved_conversation()
    if not loop_state.prompt_accepted or not has_saved_after:
        _restore_overflow_inbox(agent, loop_state.dispatched_inbox_for_overflow)
    else:
        loop_state.dispatched_inbox_for_overflow.clear()
    loop_state.sent_this_attempt = False
    if not has_saved_after:
        loop_state.prompt_accepted = False
        loop_state.active_prompt = initial_prompt
        loop_state.settled_prompt_after_turn = initial_prompt
    elif (
        loop_state.prompt_accepted
        and loop_state.active_prompt == loop_state.settled_prompt_after_turn
    ):
        loop_state.active_prompt = TRANSIENT_CONTINUATION_PROMPT
    return False


async def try_self_heal_local_submission_fault(
    agent: BaseAgent,
    *,
    reason: str,
    recoveries: int,
    step: str,
    error: BaseException | None = None,
) -> bool:
    """Archive or purge a degraded non-blind conversation once in place and retry `step` on Turn 1."""
    if (
        agent.pending_kick is not None
        or recoveries >= 1
        or agent.role_name == "Checker"
        or agent.base_workflow.shutting_down
        or agent.agent_runtime.closed
        or agent.state == AgentState.RETIRED
    ):
        return False
    had_substantive_work = await asyncio.to_thread(agent.has_substantive_work_history)
    if agent.agent_runtime.operator_chat_owned and (
        had_substantive_work or agent.active_step_name is None
    ):
        return False
    if agent.state == AgentState.FAILED:
        await agent.set_state(AgentState.READY)
    healed = await _reset_or_purge_conversation_for_recovery(
        agent,
        had_substantive_work=had_substantive_work,
        reason=reason,
        log_context="local submission self-heal",
        allow_operator_chat_reset=False,
        fail_state_on_reset_error=True,
    )
    if not healed:
        return False
    logger.warning(
        "{agent} hit conversation-local step fault during {step} ({reason}); "
        "retrying once in a fresh Turn-1 conversation{detail}.",
        agent=agent.get_full_name(),
        step=step,
        reason=reason,
        detail=f": {error}" if error is not None else "",
    )
    return True


async def try_rollback_first_lap_overlay_on_fault(
    agent: BaseAgent,
    *,
    hook_name: str,
    error: BaseException,
    dispatched_inbox_for_overflow: list[InboxMessage] | None = None,
) -> bool:
    """Roll back a freshly hot-switched `.workflow-switch` overlay in `<1ms` on a first-lap fault.

    Verifies the faulting node belongs to `active_overlay`, rolls back the overlay, restores any
    unconsumed inbox messages, refreshes the seat's system prompt, isolates a potentially
    contaminated conversation, and ensures the runtime is healthy so the outer driver re-renders
    the step cleanly against the rolled-back workflow templates.
    """
    if agent.role_name in ("Coordinator", "Checker"):
        return False
    if agent.base_workflow.shutting_down:
        return False
    if isinstance(
        error, (AgentQuotaExhaustedError, AgentKickedTurnError, AgentContextOverflowError)
    ):
        return False
    if is_closed_runtime_turn_race(
        error,
        agent,
        workflow_stopping=agent.base_workflow.shutting_down,
    ):
        return False
    if (
        agent.pending_preempt_steer is not None
        and agent.pending_preempt_steer[0] == agent.turn_attempt_generation
    ):
        return False
    if not isinstance(error, (AgentStepSubmissionError, AgentNonRetryableTurnError)):
        typed_err, _ = classify_turn_error(
            agent.get_full_name(),
            error,
            model_verified=agent.ensure_model_verified_from_history(),
            configured_model=agent.agent_runtime.agent_config.model,
            harness=agent.agent_runtime.harness_name,
        )
        if isinstance(
            typed_err,
            (AgentQuotaExhaustedError, AgentKickedTurnError, AgentContextOverflowError),
        ) or is_preempt_interruption_error(typed_err):
            return False
        if not isinstance(typed_err, (AgentNonRetryableTurnError, AgentStepSubmissionError)):
            return False
    fault_nodes = tuple(agent.resolved_active_work_node_ids())
    rolled_back = await _try_rollback_active_overlay_on_first_lap_fault(
        agent.base_workflow,
        hook_name=hook_name,
        error=error,
        fault_node_ids=fault_nodes,
    )
    if not rolled_back:
        return False
    if dispatched_inbox_for_overflow:
        _restore_overflow_inbox(agent, dispatched_inbox_for_overflow)
    agent.step_tool_calls = None
    with suppress(OSError, ValueError, RuntimeError):
        agent.refresh_system_prompt()
    had_substantive_work = await asyncio.to_thread(agent.has_substantive_work_history)
    if had_substantive_work:
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            await agent.reset_conversation()
        write_pending_turn1_briefing(
            agent.base_workflow.workflow_runtime_directory,
            agent.get_full_name(),
            kind="boundary",
            reason=hook_name,
            role=agent.role_name,
            planned=False,
        )
    else:
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            async with agent.sync_runtime_system_prompt_across_reset():
                await agent.agent_runtime.discard_unsettled_conversation(rebind_entry_pane=True)
    agent.clear_prompt_observation_state()
    if not agent.agent_runtime.closed and not await agent.agent_runtime.is_healthy():
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            await agent.agent_runtime.reconnect(initial_state=AgentState.READY.value)
    if agent.state in (AgentState.RUNNING, AgentState.FAILED):
        await agent.set_state(AgentState.READY)
    return True


# ------------------------------------------------------------------
# Private recovery stage helpers
# ------------------------------------------------------------------


async def _try_rollback_active_overlay_on_first_lap_fault(
    workflow: BaseWorkflow,
    *,
    hook_name: str,
    error: BaseException,
    fault_node_ids: Sequence[str] = (),
) -> bool:
    """Atomically roll back an active `.workflow-switch` overlay in `<1ms` on a first-lap fault.

    Uses duck-typed overlay attributes (`active_overlay`, `overlay_for_node`, `node_overlays`,
    `rollback_overlay`, `exploration_pool`) so `workflow_runtimes/` stays workflow-neutral
    while protecting live `.workflow-switch` sessions when a candidate triggers a first-lap
    turn or submission crash before any node settles on the new overlay.

    Multi-slot ownership guard: when `fault_node_ids` is non-empty, confirms at least one
    faulting node is actually bound to `active_overlay` (not pinned to an older overlay in
    `node_overlays`) before rolling back, and reads `exploration_pool.list()` via
    `asyncio.to_thread` so SQLite never blocks the event loop.
    """
    active_overlay = getattr(workflow, "active_overlay", None)
    rollback_fn = getattr(workflow, "rollback_overlay", None)
    if active_overlay is None or not callable(rollback_fn):
        return False
    overlay_dir = getattr(active_overlay, "package_dir", None)
    if not isinstance(overlay_dir, Path):
        return False
    overlay_source_dir = getattr(active_overlay, "source_dir", None)
    if not isinstance(overlay_source_dir, Path):
        overlay_source_dir = overlay_dir

    clean_fault_nodes = tuple(str(nid).strip() for nid in fault_node_ids if str(nid).strip())
    if clean_fault_nodes:
        overlay_for_node = getattr(workflow, "overlay_for_node", None)
        node_overlays = getattr(workflow, "node_overlays", None)
        if callable(overlay_for_node):
            if not any(overlay_for_node(nid) is active_overlay for nid in clean_fault_nodes):
                return False
        elif isinstance(node_overlays, Mapping) and not any(
            node_overlays.get(nid, active_overlay) is active_overlay
            for nid in clean_fault_nodes
        ):
            return False

    pool = getattr(workflow, "exploration_pool", None)
    if pool is not None:
        from forersi.workflow_runtimes.monitoring.session_monitor import (
            matches_workflow_source,
            normalize_workflow_source_targets,
        )

        targets = normalize_workflow_source_targets(str(overlay_dir)) | (
            normalize_workflow_source_targets(str(overlay_source_dir))
            if overlay_source_dir != overlay_dir
            else frozenset()
        )
        try:
            items = await asyncio.to_thread(pool.list)
            settled_on_overlay = sum(
                1
                for item in items
                if item.status in ("mature", "retired", "rejected")
                and matches_workflow_source(item.workflow_source, targets)
            )
        except (sqlite3.Error, OSError, ValueError) as pool_error:
            logger.warning(
                "Skipping first-lap `.workflow-switch` overlay rollback for {} after {} "
                "because exploration pool could not be read: {}",
                overlay_dir,
                hook_name,
                pool_error,
            )
            return False
        if settled_on_overlay > 0:
            return False

    # Re-verify `active_overlay` did not change across the `to_thread` yield.
    if getattr(workflow, "active_overlay", None) is not active_overlay:
        return False
    logger.warning(
        "Auto-rolling back first-lap `.workflow-switch` overlay {} after {}: {}",
        overlay_dir,
        hook_name,
        error,
    )
    rollback_fn(active_overlay, hook_name, error)
    return True


async def _try_rotate_expired_auth_profile(agent: BaseAgent, detail: str) -> bool:
    """Fail over onto a healthy saved account profile when an isolated profile's login expires.

    Records whole-account `"*"` expiration in `quota_state.json` (migrating sibling seats across
    model families) strictly when a healthy backup profile takes over; rolls back `"*"` immediately
    via `max_exhausted_at=now` when no backup exists.
    """
    if (
        agent.base_workflow.shutting_down
        or agent.agent_runtime.closed
        or agent.state in (AgentState.RETIRED, AgentState.FAILED)
    ):
        return False
    normalized = normalize_budget_harness_key(agent.agent_runtime.harness_name)
    if (
        normalized not in ISOLATED_PROFILE_HARNESSES
        or agent.agent_runtime.session_auth_mode() == "api_key"
    ):
        return False
    launched = agent.agent_runtime.launched_profile_stamp
    current_id = (
        launched[0]
        if launched is not None and launched[0] and launched[0] != SIGNED_OUT_PROFILE_ID
        else agent.agent_runtime.resolve_member_oauth_profile_id()
    )
    if current_id == SIGNED_OUT_PROFILE_ID:
        return False
    runtime_model = agent.agent_runtime.model_selection()[0]
    target_model = runtime_model or agent.agent_runtime.agent_config.model
    session_dir = agent.agent_scheduler.session_directory or agent.agent_runtime.workflow_directory
    now = time.time()
    await asyncio.to_thread(
        record_profile_quota_exhausted,
        normalized,
        current_id,
        model=None,
        runtime_model=None,
        reason=detail,
        resets_at=None,
        auth_expired=True,
        now=now,
    )
    backup = await asyncio.to_thread(
        failover_member_oauth_profile,
        normalized,
        session_dir,
        agent.workgroup.workgroup_name,
        agent.agent_name,
        exhausted_profile_id=current_id,
        model=target_model,
        now=now,
    )
    if backup is None:
        await asyncio.to_thread(
            clear_profile_quota_exhaustion,
            normalized,
            current_id,
            exact_key="*",
            max_exhausted_at=now,
            now=now,
        )
        return False
    target_profile_id = backup.profile_id

    for member in tuple(agent.agent_scheduler.active_agents):
        if canonical_harness_name(member.agent_runtime.harness_name) == normalized:
            member.agent_runtime.sync_profile_reload_if_needed()

    rebound = await rebind_member_credentials_in_place(
        agent,
        fail_fast=True,
        ready_if_idle=True,
        publish_states=True,
    )
    if not rebound:
        return False
    logger.info(
        "Rotated {} account from {} to {} after session sign-in expired on {}",
        normalized,
        current_id,
        target_profile_id,
        agent.get_full_name(),
    )
    return True


def _active_recovery_profile_key(agent: BaseAgent) -> tuple[str, str]:
    """Return `(profile_id, cred_tag)` used to track auth/quota recovery loops across OAuth and API-key pools."""
    stamp = agent.agent_runtime.launched_profile_stamp
    if stamp is not None and stamp[0]:
        cred_tag = stamp[3] if len(stamp) >= 4 else ""
        return (stamp[0], cred_tag)
    return (agent.agent_runtime.resolve_member_oauth_profile_id() or "default", "")


def _format_recovery_profile_key(profile_key: tuple[str, str]) -> str:
    """Format `(profile_id, cred_tag)` cleanly for log messages."""
    profile_id, cred_tag = profile_key
    return f"{profile_id} ({cred_tag})" if cred_tag else profile_id


async def _consume_credential_recovery_backoff(
    agent: BaseAgent,
    loop_state: TurnAttemptLoopState,
    *,
    profile_before: tuple[str, str],
    profile_after: tuple[str, str],
    step: str,
    detail: str,
) -> bool:
    """Enforce bounded retries and exponential backoff on auth/quota credential recovery.

    Returns `False` when the retry cap is exhausted, the same failing `(profile_id, cred_tag)` has
    reloaded repeatedly (for example, an external daemon touching credential mtime on a banned
    account or key), or credential rotation cycled back onto a credential that already failed
    during this turn.
    """
    before_label = _format_recovery_profile_key(profile_before)
    after_label = _format_recovery_profile_key(profile_after)
    if loop_state.credential_recovery_attempts >= agent.CREDENTIAL_RECOVERY_RETRY_LIMIT:
        logger.warning(
            "{} exhausted credential recovery retry limit ({}) during {}: {}",
            agent.get_full_name(),
            agent.CREDENTIAL_RECOVERY_RETRY_LIMIT,
            step,
            detail,
        )
        return False
    prior_before_count = loop_state.failed_profile_counts.get(profile_before, 0) + 1
    loop_state.failed_profile_counts[profile_before] = prior_before_count
    if (
        profile_after == profile_before
        and prior_before_count > agent.SAME_PROFILE_CREDENTIAL_RELOAD_LIMIT
    ):
        logger.warning(
            "{} hit repeated credential reload failures on {} ({} times) during {}; "
            "breaking zero-progress loop.",
            agent.get_full_name(),
            before_label,
            prior_before_count,
            step,
        )
        return False
    if (
        profile_after != profile_before
        and loop_state.failed_profile_counts.get(profile_after, 0) > 0
    ):
        logger.warning(
            "{} credential rotation cycled back to already-failed {} during {}; breaking loop.",
            agent.get_full_name(),
            after_label,
            step,
        )
        return False
    loop_state.credential_recovery_attempts += 1
    delay = min(
        agent.CREDENTIAL_RECOVERY_BACKOFF_MAX_SECONDS,
        agent.CREDENTIAL_RECOVERY_BACKOFF_BASE_SECONDS
        * (2 ** (loop_state.credential_recovery_attempts - 1)),
    ) * random.uniform(0.80, 1.25)
    logger.info(
        "{} credential recovery attempt {}/{} during {} ({} -> {}); backing off {:.1f}s.",
        agent.get_full_name(),
        loop_state.credential_recovery_attempts,
        agent.CREDENTIAL_RECOVERY_RETRY_LIMIT,
        step,
        before_label,
        after_label,
        delay,
    )
    await asyncio.sleep(delay)
    return not agent.base_workflow.shutting_down


async def _recover_after_turn_error(
    agent: BaseAgent,
    error: BaseException,
    *,
    attempt: int,
    limit: int,
    step: str,
    loop_state: TurnAttemptLoopState,
) -> tuple[int, bool]:
    """Return `(updated_transient_attempts, resume_original_wait)` after classifying `error`."""
    label = (
        f"{agent.get_full_name()} ({agent.agent_runtime.agent_config.model})"
        if agent.agent_runtime.agent_config.model
        else agent.get_full_name()
    )
    while True:
        if agent.base_workflow.shutting_down or agent.state in (
            AgentState.RETIRED,
            AgentState.FAILED,
        ):
            raise error
        detail = str(error).strip() or type(error).__name__
        if is_session_auth_expired_error(detail) or INVALID_API_KEY_RE.search(detail):
            profile_before = _active_recovery_profile_key(agent)
            rotated_auth = (
                loop_state.credential_recovery_attempts < agent.CREDENTIAL_RECOVERY_RETRY_LIMIT
                and await _try_rotate_expired_auth_profile(agent, detail)
            )
            if rotated_auth:
                profile_after = _active_recovery_profile_key(agent)
                if await _consume_credential_recovery_backoff(
                    agent,
                    loop_state,
                    profile_before=profile_before,
                    profile_after=profile_after,
                    step=step,
                    detail=detail,
                ):
                    return max(0, attempt - 1), False
                if agent.base_workflow.shutting_down:
                    raise error
                agent.base_workflow.set_harness_auth_required(
                    agent.agent_runtime.harness_name, True
                )
                # `_try_rotate_expired_auth_profile` already switched this seat onto a backup
                # profile; never fall through into `AgentQuotaExhaustedError` recovery and
                # falsely mark that backup profile exhausted.
                typed_auth_error, _ = classify_turn_error(
                    label,
                    error,
                    model_verified=agent.ensure_model_verified_from_history(),
                    configured_model=agent.agent_runtime.agent_config.model,
                    harness=agent.agent_runtime.harness_name,
                )
                if isinstance(typed_auth_error, AgentQuotaExhaustedError):
                    typed_auth_error.agent = agent
                    await agent.set_state(AgentState.QUOTA_EXHAUSTED)
                    raise typed_auth_error from error
            else:
                agent.base_workflow.set_harness_auth_required(
                    agent.agent_runtime.harness_name, True
                )
        typed_error, base_delay = classify_turn_error(
            label,
            error,
            model_verified=agent.ensure_model_verified_from_history(),
            configured_model=agent.agent_runtime.agent_config.model,
            harness=agent.agent_runtime.harness_name,
        )
        if isinstance(typed_error, AgentContextOverflowError):
            raise typed_error from error
        if isinstance(typed_error, AgentQuotaExhaustedError):
            typed_error.agent = agent
            profile_before = _active_recovery_profile_key(agent)
            if loop_state.credential_recovery_attempts < agent.CREDENTIAL_RECOVERY_RETRY_LIMIT:
                current_stamp = agent.agent_runtime.current_credential_stamp()
                current_key = (
                    current_stamp[0] or "default",
                    current_stamp[3] if len(current_stamp) >= 4 else "",
                )
                same_profile_reload_exhausted = (
                    current_key == profile_before
                    and loop_state.failed_profile_counts.get(profile_before, 0)
                    >= agent.SAME_PROFILE_CREDENTIAL_RELOAD_LIMIT
                )
                reloaded_ext = (
                    False
                    if same_profile_reload_exhausted
                    else await agent.agent_runtime.try_reload_mid_turn_credentials()
                )
                if reloaded_ext and not await asyncio.to_thread(agent.has_substantive_work_history):
                    try:
                        async with agent.sync_runtime_system_prompt_across_reset():
                            await agent.agent_runtime.discard_unsettled_conversation(
                                rebind_entry_pane=True
                            )
                    except TURN_RUNTIME_EXCEPTIONS as exc:
                        logger.debug(
                            "Failed to discard unsettled Turn-1 conversation after mid-turn credential reload for {}: {}",
                            agent.get_full_name(),
                            exc,
                        )
                    agent.clear_prompt_observation_state()
                switched_in_place = reloaded_ext or (
                    await try_switch_quota_exhausted_account_in_place(agent, str(typed_error))
                )
                if switched_in_place:
                    profile_after = _active_recovery_profile_key(agent)
                    if await _consume_credential_recovery_backoff(
                        agent,
                        loop_state,
                        profile_before=profile_before,
                        profile_after=profile_after,
                        step=step,
                        detail=str(typed_error),
                    ):
                        agent.base_workflow.set_harness_auth_required(
                            agent.agent_runtime.harness_name, False
                        )
                        if not agent.agent_runtime.has_saved_conversation():
                            agent.clear_prompt_observation_state()
                        if agent.state != AgentState.RUNNING:
                            agent.state = AgentState.READY
                        logger.info(
                            "Switched credentials in place on {}; continuing {} on the same conversation without retiring.",
                            agent.agent_runtime.harness_name,
                            agent.get_full_name(),
                        )
                        return max(0, attempt - 1), False
                    if agent.base_workflow.shutting_down:
                        raise error
            await agent.set_state(AgentState.QUOTA_EXHAUSTED)
            raise typed_error from error
        if isinstance(typed_error, AgentNonRetryableTurnError):
            await agent.set_state(AgentState.FAILED)
            raise typed_error from error
        if attempt > limit:
            if agent.state not in (AgentState.RETIRED, AgentState.FAILED):
                await agent.set_state(AgentState.READY)
            raise typed_error from error

        raw_delay = max(
            base_delay,
            min(agent.MAX_TRANSIENT_BACKOFF_SECONDS, base_delay * (2 ** (attempt - 1))),
        )
        delay = raw_delay * random.uniform(0.80, 1.25)
        logger.warning(
            "{agent} transient error during {step} (retry {attempt}/{limit}), retrying in {delay:.1f}s: {error}",
            agent=agent.get_full_name(),
            step=step,
            attempt=attempt,
            limit=limit,
            delay=delay,
            error=error,
        )
        await asyncio.sleep(delay)
        if agent.base_workflow.shutting_down:
            raise typed_error from error
        is_healthy = await agent.agent_runtime.is_healthy()
        if (
            isinstance(error, PromptStartTimeout)
            and is_healthy
            and (
                agent.agent_runtime.last_prompt_accepted or agent.agent_runtime.failure is not None
            )
        ):
            # A late start may have already accepted or settled during backoff; read its result once without purging.
            return attempt, True
        if (
            agent.agent_runtime.has_saved_conversation()
            or bool(agent.agent_runtime.conversation_files())
        ) and not await asyncio.to_thread(agent.has_substantive_work_history):
            await agent.discard_unsettled_conversation(rebind_entry_pane=True)
            is_healthy = await agent.agent_runtime.is_healthy()
        if is_healthy:
            return attempt, False
        logger.info(
            "{} control channel disconnected; restarting member runtime",
            agent.get_full_name(),
        )
        try:
            reconnected = await agent.agent_runtime.reconnect(initial_state=AgentState.READY.value)
        except TURN_RUNTIME_EXCEPTIONS as reconnect_error:
            if (
                agent.base_workflow.shutting_down
                or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                or agent.agent_runtime.closed
            ):
                raise reconnect_error from error
            logger.warning(
                "{} reconnect attempt failed: {}", agent.get_full_name(), reconnect_error
            )
            error = reconnect_error
            attempt += 1
            continue
        if not reconnected:
            await agent.set_state(AgentState.FAILED)
            raise typed_error from error
        if not agent.agent_runtime.has_saved_conversation():
            agent.clear_prompt_observation_state()
        agent.state = AgentState.READY
        return attempt, False


async def _try_recover_missing_native_session(
    agent: BaseAgent,
    error: BaseException,
    *,
    recoveries: int,
    had_saved_conversation: bool,
    step: str,
) -> bool:
    """Archive or purge a missing/cross-profile native session once and continue on a fresh window."""
    if (
        agent.pending_kick is not None
        or recoveries >= 1
        or not had_saved_conversation
        or not is_missing_native_session_error(error)
        or agent.base_workflow.shutting_down
        or agent.state in (AgentState.RETIRED, AgentState.FAILED)
    ):
        return False
    had_substantive_work = await asyncio.to_thread(agent.has_substantive_work_history)
    recovered = await _reset_or_purge_conversation_for_recovery(
        agent,
        had_substantive_work=had_substantive_work,
        reason="missing_native_conversation_recovery",
        log_context="missing-session self-heal",
        allow_operator_chat_reset=True,
        fail_state_on_reset_error=False,
    )
    if not recovered:
        return False
    logger.warning(
        "{agent} saved conversation is unavailable under the active profile during {step}; "
        "continuing on a fresh conversation: {error}",
        agent=agent.get_full_name(),
        step=step,
        error=error,
    )
    return True


async def _try_recover_context_overflow(
    agent: BaseAgent,
    overflow_error: AgentContextOverflowError,
    *,
    recoveries: int,
    step: str,
) -> bool:
    """Rotate to a fresh conversation on context overflow up to `CONTEXT_OVERFLOW_RECOVERY_LIMIT`."""
    can_rotate = (
        agent.pending_kick is None
        and recoveries < agent.CONTEXT_OVERFLOW_RECOVERY_LIMIT
        and not agent.base_workflow.shutting_down
        and (not agent.agent_runtime.operator_chat_owned or agent.active_step_name is not None)
        and agent.state not in (AgentState.RETIRED, AgentState.FAILED)
    )
    if can_rotate:
        reset_ok = False
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            reset_ok = await agent.reset_conversation(allow_operator_chat_reset=True)
        if agent.pending_kick is not None:
            return False
        if reset_ok:
            write_pending_turn1_briefing(
                agent.base_workflow.workflow_runtime_directory,
                agent.get_full_name(),
                kind="overflow",
                reason="context_overflow",
                role=agent.role_name,
                planned=False,
            )
            if agent.state == AgentState.RUNNING:
                await agent.set_state(AgentState.READY)
            logger.warning(
                "{agent} hit context window overflow during {step} (rotation {attempt}/{limit}); "
                "reset conversation and retrying with on-disk handoff: {error}",
                agent=agent.get_full_name(),
                step=step,
                attempt=recoveries + 1,
                limit=agent.CONTEXT_OVERFLOW_RECOVERY_LIMIT,
                error=overflow_error,
            )
            return True
    await agent.set_state(AgentState.FAILED)
    return False


def _restore_overflow_inbox(
    agent: BaseAgent,
    dispatched_inbox_for_overflow: list[InboxMessage],
) -> None:
    """Re-queue inbox notices consumed by a failed/overflowed turn before rotating or retrying."""
    if dispatched_inbox_for_overflow or agent.last_dispatched_inbox:
        agent.inbox = coalesce_inbox_messages(
            [*dispatched_inbox_for_overflow, *agent.last_dispatched_inbox, *agent.inbox],
            max_messages=agent.MAX_INBOX_MESSAGES,
        )
        dispatched_inbox_for_overflow.clear()
        agent.last_dispatched_inbox.clear()
    agent.last_dispatched_compaction_reanchor = False


def _mark_calls_interrupted(
    calls: StepToolCalls | None,
    expected: ExpectedToolCalls | None,
    *,
    sent_this_attempt: bool,
) -> None:
    if (
        sent_this_attempt
        and calls is not None
        and calls.expected is expected
        and calls.outcome is None
    ):
        calls.outcome = "interrupted"


async def _settle_post_submission_fault(
    agent: BaseAgent,
    *,
    calls: StepToolCalls,
    error: BaseException,
) -> None:
    """Latch an already-accepted tool submission and reconcile trailing auth/quota faults."""
    calls.outcome = "submitted"
    agent.model_verified = True
    agent.turns_settled_in_window += 1
    agent.turns_since_principles_refresh += 1
    if agent.active_step_name and not agent.last_principles_refresh_step:
        agent.last_principles_refresh_step = agent.active_step_name
    commit_delivered_operator_intent(agent)
    if agent.pending_kick is None and agent.last_dispatched_handoff:
        clear_pending_turn1_briefing(
            agent.base_workflow.workflow_runtime_directory,
            agent.get_full_name(),
        )
    agent.last_dispatched_handoff = False
    await agent.refresh_turn_usage_and_tool_counts()
    detail = str(error).strip() or type(error).__name__
    label = (
        f"{agent.get_full_name()} ({agent.agent_runtime.agent_config.model})"
        if agent.agent_runtime.agent_config.model
        else agent.get_full_name()
    )
    rotated_expired_auth = False
    if is_session_auth_expired_error(detail) or INVALID_API_KEY_RE.search(detail):
        rotated_expired_auth = await _try_rotate_expired_auth_profile(agent, detail)
        if not rotated_expired_auth:
            agent.base_workflow.set_harness_auth_required(agent.agent_runtime.harness_name, True)
    post_submit_quota_error: AgentQuotaExhaustedError | None = None
    if not rotated_expired_auth:
        typed_error, _ = classify_turn_error(
            label,
            error,
            model_verified=agent.ensure_model_verified_from_history(),
            configured_model=agent.agent_runtime.agent_config.model,
            harness=agent.agent_runtime.harness_name,
        )
        if isinstance(typed_error, AgentQuotaExhaustedError):
            if await agent.agent_runtime.try_reload_mid_turn_credentials() or (
                await try_switch_quota_exhausted_account_in_place(agent, str(typed_error))
            ):
                agent.base_workflow.set_harness_auth_required(
                    agent.agent_runtime.harness_name, False
                )
            else:
                typed_error.agent = agent
                post_submit_quota_error = typed_error
                agent.post_submission_quota_error = typed_error
                await agent.agent_scheduler.report_quota_exhausted(agent, reason=str(typed_error))
    target_idle = agent.idle_state
    if (
        post_submit_quota_error is None
        and not agent.base_workflow.shutting_down
        and (agent.agent_runtime.has_pending_prompt or not await agent.agent_runtime.is_healthy())
    ):
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            if await agent.agent_runtime.reconnect(initial_state=target_idle.value):
                agent.state = target_idle
    agent.collect_undelivered_messages()
    if agent.state == AgentState.RUNNING:
        await agent.set_state(target_idle)


async def _try_continue_after_preempt_interruption(
    agent: BaseAgent,
    error: BaseException,
    *,
    initial_prompt: str,
    loop_state: TurnAttemptLoopState,
    expected: ExpectedToolCalls | None,
    calls: StepToolCalls | None,
    eff_step: str,
    active_generation: int,
) -> bool:
    """Continue on the existing conversation when a turn aborted due to `preempt_and_steer`."""
    if (
        agent.pending_preempt_steer is None
        or agent.pending_preempt_steer[0] != active_generation
        or agent.agent_runtime.closed
        or is_closed_runtime_turn_race(
            error,
            agent,
            workflow_stopping=agent.base_workflow.shutting_down,
        )
        or isinstance(error, TurnWallClockTimeoutError)
        or is_missing_native_session_error(error)
        or is_session_auth_expired_error(str(error))
        or agent.base_workflow.shutting_down
    ):
        return False

    _, steer_sender, steer_text = agent.pending_preempt_steer
    agent.pending_preempt_steer = None
    typed_preempt, _ = classify_turn_error(
        agent.get_full_name(),
        error,
        model_verified=agent.ensure_model_verified_from_history(),
        configured_model=agent.agent_runtime.agent_config.model,
        harness=agent.agent_runtime.harness_name,
    )
    if not is_preempt_interruption_error(typed_preempt):
        return False

    _mark_calls_interrupted(calls, expected, sent_this_attempt=loop_state.sent_this_attempt)
    if not await agent.agent_runtime.is_healthy():
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            await agent.agent_runtime.reconnect(initial_state=AgentState.READY.value)
    if agent.state in (AgentState.RUNNING, AgentState.FAILED):
        await agent.set_state(AgentState.READY)
    steer_continuation = format_direct_speaker_note(
        steer_sender,
        steer_text,
        multi_speaker=False,
    )
    has_saved_after = agent.agent_runtime.has_saved_conversation()
    accepted_before_preempt = has_saved_after and (
        loop_state.prompt_accepted
        or (loop_state.sent_this_attempt and agent.agent_runtime.last_prompt_accepted)
    )
    if accepted_before_preempt:
        loop_state.dispatched_inbox_for_overflow.clear()
        loop_state.active_prompt = steer_continuation
        loop_state.prompt_accepted = True
    else:
        _restore_overflow_inbox(agent, loop_state.dispatched_inbox_for_overflow)
        base_prompt = loop_state.active_prompt if has_saved_after else initial_prompt
        loop_state.active_prompt = (
            base_prompt
            if steer_continuation in base_prompt
            else f"{base_prompt}\n\n{steer_continuation}"
        )
        loop_state.prompt_accepted = False
    loop_state.sent_this_attempt = False
    logger.info(
        "{agent} turn interrupted during active preempt_and_steer ({step}); "
        "continuing on existing conversation without reset: {error}",
        agent=agent.get_full_name(),
        step=eff_step,
        error=error,
    )
    return True


async def _reset_or_purge_conversation_for_recovery(
    agent: BaseAgent,
    *,
    had_substantive_work: bool,
    reason: str,
    log_context: str,
    allow_operator_chat_reset: bool,
    fail_state_on_reset_error: bool,
) -> bool:
    """Flush billing, archive or purge conversation in place, and arm Turn-1 recovery briefing."""
    bound_nodes = agent.active_usage_node_ids() or agent.temporary_bound_node_ids
    if had_substantive_work:
        try:
            await agent.base_workflow.record_member_turn_usage_async(agent, node_ids=bound_nodes)
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.debug(
                "Failed to record member turn usage before {} for {}: {}",
                log_context,
                agent.get_full_name(),
                exc,
            )
    reset_ok = False
    try:
        if had_substantive_work:
            reset_ok = await agent.reset_conversation(
                allow_operator_chat_reset=allow_operator_chat_reset
            )
        else:
            async with agent.sync_runtime_system_prompt_across_reset():
                reset_ok = await agent.agent_runtime.discard_unsettled_conversation(
                    rebind_entry_pane=True
                )
    except TURN_RUNTIME_EXCEPTIONS as exc:
        logger.debug(
            "Failed to reset or discard conversation during {} for {}: {}",
            log_context,
            agent.get_full_name(),
            exc,
        )
    if had_substantive_work:
        try:
            await agent.base_workflow.record_member_turn_usage_async(agent, node_ids=bound_nodes)
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.debug(
                "Failed to record member turn usage after {} for {}: {}",
                log_context,
                agent.get_full_name(),
                exc,
            )
    if agent.pending_kick is not None:
        return False
    if not reset_ok and agent.agent_runtime.has_saved_conversation() and had_substantive_work:
        if fail_state_on_reset_error:
            await agent.set_state(AgentState.FAILED)
        return False
    agent.clear_prompt_observation_state()
    if had_substantive_work and agent.role_name != "Checker":
        write_pending_turn1_briefing(
            agent.base_workflow.workflow_runtime_directory,
            agent.get_full_name(),
            kind="boundary",
            reason=reason,
            role=agent.role_name,
            planned=False,
        )
    if agent.state == AgentState.RUNNING:
        await agent.set_state(AgentState.READY)
    return agent.pending_kick is None
