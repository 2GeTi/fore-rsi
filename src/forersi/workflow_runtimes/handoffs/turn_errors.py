# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Agent turn fault taxonomy, error classification, and workspace specimen archival on kick."""

from __future__ import annotations

import asyncio
import re
import sqlite3
import subprocess
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from subprocess import CalledProcessError
from typing import TYPE_CHECKING

import httpx2
from loguru import logger
from websockets.exceptions import WebSocketException

from forersi.agent_runtimes.account_profiles import (
    BURST_RATE_LIMIT_RE,
    GENERIC_QUOTA_EXCEEDED_RE,
    INVALID_API_KEY_RE,
    QUOTA_EXHAUSTED_RE,
    SESSION_AUTH_EXPIRED_RE,
    classify_profile_quota_or_auth_fault,
    is_burst_rate_limit_fault,
    is_session_auth_expired_error,
    parse_burst_retry_delay_seconds,
)
from forersi.agent_runtimes.antigravity.customizations import is_known_agy_model
from forersi.utils.paths import write_private_bytes
from forersi.workflow_runtimes.exploration_pool.git_lineage import (
    MAX_SNAPSHOT_UNTRACKED_FILE_BYTES,
    MAX_SNAPSHOT_UNTRACKED_TOTAL_BYTES,
    collect_validated_extra_paths,
)
from forersi.workflow_runtimes.handoffs.briefing import KickDirective
from forersi.workflow_runtimes.workspaces.patches import (
    assemble_and_write_patch,
    collect_directory_fallback_diff,
)
from forersi.workflow_runtimes.workspaces.provisioning import (
    clean_git_subprocess_env,
    is_populated_checkout_directory,
    resolve_git_head,
    run_git,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

EMPTY_GIT_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

__all__ = [
    "BURST_RATE_LIMIT_RE",
    "CLAUDE_THINKING_SIGNATURE_RE",
    "CONTEXT_OVERFLOW_RE",
    "DETERMINISTIC_MODEL_ARG_RE",
    "EMPTY_GIT_TREE_SHA",
    "GENERIC_QUOTA_EXCEEDED_RE",
    "INVALID_API_KEY_RE",
    "INVALID_MODEL_RE",
    "MISSING_NATIVE_SESSION_RE",
    "NON_RETRYABLE_TURN_RE",
    "QUOTA_EXHAUSTED_RE",
    "SESSION_AUTH_EXPIRED_RE",
    "TRANSIENT_CONTINUATION_PROMPT",
    "TURN_RUNTIME_EXCEPTIONS",
    "UPSTREAM_TRANSIENT_RE",
    "AgentContextOverflowError",
    "AgentKickedTurnError",
    "AgentNonRetryableTurnError",
    "AgentQuotaExhaustedError",
    "AgentStepSubmissionError",
    "AgentTransientTurnError",
    "AgentTurnError",
    "MemberTurnFaultGuard",
    "archive_and_reset_git_workspace",
    "classify_turn_error",
    "extract_quota_errors",
    "extract_turn_faults",
    "first_recoverable_fault",
    "is_closed_runtime_turn_race",
    "is_conversation_local_turn_fault",
    "is_missing_native_session_error",
    "is_preempt_interruption_error",
    "is_wall_clock_turn_timeout",
    "isolate_local_worker_fault",
    "snapshot_git_workspace_patch",
]

TURN_RUNTIME_EXCEPTIONS = (
    RuntimeError,
    OSError,
    CalledProcessError,
    TimeoutError,
    httpx2.HTTPError,
    WebSocketException,
)

UPSTREAM_TRANSIENT_RE = re.compile(
    r"(?:\b(?:http(?:/\d(?:\.\d)?)?|status(?:[\s_-]?code)?|error(?:[\s_-]?code)?|code|returned|response)\s*[:=(]?\s*)"
    r"(?:408|429|500|502|503|504|529)(?![.\w/-])"
    r"|(?<![.\w/:-])(?:408|429|500|502|503|504|529)\s+"
    r"(?:request timeout|too many requests|internal server error|bad gateway|service unavailable|gateway timeout|overloaded|resource[_ ]exhausted|status)\b"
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
    r"|\bno model found matching\b"
    r"|\bprovider\s+['\"]?[^\s'\"]+['\"]?\s+not found\b"
    r"|\binvalid model selection\b"
    r"|do not have access to (?:the )?model\b"
    r"|\bis not available on the [^\n]{1,60} plan\b",
    re.IGNORECASE,
)

DETERMINISTIC_MODEL_ARG_RE = re.compile(
    r"--effort is not supported for model\b"
    r"|\bconflicts with --effort\b"
    r"|\bhas no [\"']?[a-z0-9_-]+[\"']? effort\b"
    r"|\b(?:invalid|unsupported)\s+(?:reasoning[\s_]+)?effort\b"
    r"|\b(?:invalid|unsupported)\s+thinking\s+level\b"
    r"|\binvalid value\b[^\n]{0,60}\bfor '--(?:effort|thinking)'",
    re.IGNORECASE,
)

CONTEXT_OVERFLOW_RE = re.compile(
    r"context[_ ]length[_ ]exceeded"
    r"|maximum context length"
    r"|prompt is too long"
    r"|request too large"
    r"|input(?: is)? too long"
    r"|context window[^\n]{0,60}(?:exceeded|full|limit)"
    r"|exceeds the maximum number of tokens"
    r"|input token count exceeds"
    r"|token limit exceeded"
    r"|turn ended: (?:MAX_TOKENS|MAX_TOKEN_BUDGET_EXCEEDED)\b",
    re.IGNORECASE,
)

CLAUDE_THINKING_SIGNATURE_RE = re.compile(
    r"invalid\s+signature\s+in\s+(?:the\s+)?[`'\"]?thinking[`'\"]?\s+block"
    r"|thinking\s+block[^\n]{0,60}invalid\s+signature",
    re.IGNORECASE,
)

MISSING_NATIVE_SESSION_RE = re.compile(
    r"\b(?:thread|conversation|trajectory|session)\s+(?:id\s+)?['\"]?[0-9a-f-]{8,}['\"]?\s+not found\b"
    r"|no conversation found with session id",
    re.IGNORECASE,
)

NON_RETRYABLE_TURN_RE = re.compile(
    r"turn ended: USER_CANCELED"
    r"|paused on an interactive tool confirmation"
    r"|\binput_required\b"
    r"|turn ended: (?:SAFETY|RECITATION|TERMINAL_CUSTOM_HOOK)\b"
    r"|not available in your current location"
    r"|user location is not supported"
    r"|country, region, or territory not supported"
    r"|\bunsupported_country_region_territory\b"
    r"|\b(?:thread|conversation|trajectory|session)\s+(?:id\s+)?['\"]?[0-9a-f-]{8,}['\"]?\s+not found\b"
    r"|no conversation found with session id",
    re.IGNORECASE,
)

_MODEL_ACCESS_DENIED_RE = re.compile(
    r"do not have access to (?:the )?model\b"
    r"|\bis not available on the [^\n]{1,60} plan\b",
    re.IGNORECASE,
)
_GLOBAL_LOCATION_OR_ACCESS_ABORT_RE = re.compile(
    r"not available in your current location"
    r"|user location is not supported"
    r"|country, region, or territory not supported"
    r"|\bunsupported_country_region_territory\b"
    r"|do not have access to (?:the )?model\b"
    r"|\bis not available on the [^\n]{1,60} plan\b",
    re.IGNORECASE,
)
_OPERATOR_INTERACTIVE_ABORT_RE = re.compile(
    r"turn ended: USER_CANCELED"
    r"|paused on an interactive tool confirmation"
    r"|\binput_required\b",
    re.IGNORECASE,
)
_PREEMPT_CANCEL_TURN_RE = re.compile(
    r"turn ended:\s*(?:USER_CANCELED|TERMINAL_CUSTOM_HOOK)\b",
    re.IGNORECASE,
)
_UNRECOGNIZED_MODEL_TOKEN_RE = re.compile(
    r"--model\s+['\"]([^'\"]+)['\"]"
    r"|--model\s+([^\s)]+)"
    r"|\bmodel\s+['\"]?([^'\"\s:]+)['\"]?\s+is not recognized as a known model\b",
    re.IGNORECASE,
)
_AGENT_LABEL_MODEL_RE = re.compile(r"\(([^()\s]+)\)\s*$")
TRANSIENT_CONTINUATION_PROMPT = (
    "Your previous turn was interrupted mid-flight by a transient API fault or seamless account "
    "failover. Inspect any processes, files, or tool state already created in this turn so "
    "nothing is duplicated, then complete the required tool submission for the instructions above."
)


class AgentTurnError(RuntimeError):
    """Base exception raised when an agent turn fails due to runtime, network, or quota errors."""


class AgentTransientTurnError(AgentTurnError):
    """Raised when transient network, stream, or rate-limit errors exhaust turn recovery attempts."""


class AgentContextOverflowError(AgentTurnError):
    """Raised when a native turn overflows its context window and requires conversation rotation."""


class AgentNonRetryableTurnError(AgentTurnError):
    """Raised immediately when a turn aborts due to operator cancellation, confirmation, or invalid IDs."""


class AgentStepSubmissionError(AgentTurnError):
    """Raised when an agent settles all step attempts without completing `ExpectedToolCalls`."""

    def __init__(
        self,
        message: str,
        *,
        agent: BaseAgent | None = None,
        step: str = "",
        expected_tools: tuple[str, ...] = (),
    ) -> None:
        """Record `message`, offending `agent`, `step`, and missing `expected_tools`."""
        super().__init__(message)
        self.agent = agent
        self.step = step
        self.expected_tools = tuple(expected_tools)


class AgentQuotaExhaustedError(AgentTurnError):
    """Raised immediately (without blind retries) when model quota, credits, or auth are exhausted."""

    def __init__(
        self,
        message: str,
        *,
        agent: BaseAgent | None = None,
        quota_reported: bool = False,
    ) -> None:
        """Record `message`, the exhausted `agent` instance, and whether quota state was recorded."""
        super().__init__(message)
        self.agent = agent
        self.quota_reported = quota_reported


class AgentKickedTurnError(AgentTurnError):
    """Raised out-of-band when a supervisor aborts a poisoned turn via `kick_and_respawn`."""

    def __init__(
        self,
        directive: KickDirective,
        *,
        agent: BaseAgent | None = None,
    ) -> None:
        """Record `directive` and `agent` so the owning subflow immediately respawns Turn 1."""
        label = agent.get_full_name() if agent is not None else "agent"
        super().__init__(f"{label} turn kicked and respawned: {directive.reason}")
        self.directive = directive
        self.agent = agent


# ------------------------------------------------------------------
# Read-only fault classification and exception-group extraction
# ------------------------------------------------------------------


def is_wall_clock_turn_timeout(error: BaseException) -> bool:
    """Return `True` when `error` represents a sidecar/agent wall-clock or startup `TimeoutError`."""
    if isinstance(error, TimeoutError) or isinstance(error.__cause__, TimeoutError):
        return True
    msg_low = str(error).lower()
    return "timed out" in msg_low and (
        "wall-clock" in msg_low or "turn" in msg_low or "sidecar-checker" in msg_low
    )


def classify_turn_error(
    agent_label: str,
    error: BaseException,
    *,
    model_verified: bool = False,
    configured_model: str | None = None,
    harness: str | None = None,
) -> tuple[AgentTurnError, float]:
    """Classify a native runtime failure into `(typed_error, base_backoff_seconds)`.

    Error taxonomy:
      1. `AgentQuotaExhaustedError` (`0.0s`): billing/credits/plan capacity (`402`) or static
         invalid API key, excluding per-minute/per-second burst rate limits.
      2. `AgentContextOverflowError` (`0.0s`): genuine prompt/context window overflow
         (`context_length_exceeded`, `prompt is too long`, `context window exceeded`, `turn ended:
         MAX_TOKENS`) eligible for bounded automatic conversation rotation. Ordinary HTTP `400
         invalid input` rejections are NOT treated as context overflow so parameter or schema bugs
         do not wipe conversation history.
      3. `AgentNonRetryableTurnError` (`0.0s`): operator cancellation, interactive prompt block,
         safety/recitation stop, unsupported region/location `400` blocks, missing
         conversation/thread ID, or explicit invalid/unknown model error before `model_verified`
         is established (excluding transient startup catalog-fetch misses on known built-in models).
      4. `AgentTransientTurnError` (`5.0s` base): recoverable CLI session login expiry / account
         switch (`401` / `not logged in` / `auth timed out`), transient model-catalog fetch misses
         on known built-in or previously verified models, upstream `404 Requested entity was not
         found`, `408`/`429`/`500`/`502`/`503`/`504`/`529`, overload, or burst `RESOURCE_EXHAUSTED`.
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
    is_quota_phrase, _ = classify_profile_quota_or_auth_fault(detail)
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
    if CLAUDE_THINKING_SIGNATURE_RE.search(detail):
        return AgentTransientTurnError(f"{agent_label} cross-org thinking signature rejected: {detail}"), 1.0
    if CONTEXT_OVERFLOW_RE.search(detail):
        return AgentContextOverflowError(f"{agent_label} context window exceeded: {detail}"), 0.0
    if NON_RETRYABLE_TURN_RE.search(detail) or DETERMINISTIC_MODEL_ARG_RE.search(detail):
        return AgentNonRetryableTurnError(f"{agent_label} turn aborted: {detail}"), 0.0
    invalid_model_hit = bool(INVALID_MODEL_RE.search(detail))
    if (
        invalid_model_hit
        and not model_verified
        and not _is_transient_builtin_model_catalog_miss(
            agent_label=agent_label,
            detail=detail,
            configured_model=configured_model,
            harness=harness,
        )
    ):
        return AgentNonRetryableTurnError(f"{agent_label} turn aborted: {detail}"), 0.0
    burst_delay = (
        parse_burst_retry_delay_seconds(detail) if is_burst_rate_limit_fault(detail) else None
    )
    base_delay = (
        burst_delay
        if burst_delay is not None
        else (
            5.0
            if (
                invalid_model_hit
                or UPSTREAM_TRANSIENT_RE.search(detail)
                or is_session_auth_expired_error(detail)
            )
            else 2.0
        )
    )
    return AgentTransientTurnError(f"{agent_label} turn interrupted: {detail}"), base_delay


def _is_transient_builtin_model_catalog_miss(
    *,
    agent_label: str,
    detail: str,
    configured_model: str | None,
    harness: str | None,
) -> bool:
    """Return whether `detail` is a transient startup model-catalog fetch failure on a valid built-in model."""
    if _MODEL_ACCESS_DENIED_RE.search(detail):
        return False
    clean_harness = (harness or "").strip().lower()
    if clean_harness and clean_harness not in ("agy", "antigravity"):
        return False
    candidate = (configured_model or "").strip()
    if not candidate:
        if token_match := _UNRECOGNIZED_MODEL_TOKEN_RE.search(detail):
            candidate = (
                token_match.group(1) or token_match.group(2) or token_match.group(3) or ""
            ).strip()
        elif label_match := _AGENT_LABEL_MODEL_RE.search(agent_label):
            candidate = label_match.group(1).strip()
    return is_known_agy_model(candidate)


def first_recoverable_fault(error: BaseException) -> AgentTurnError | None:
    """Return the first `AgentTurnError` leaf inside `error` or `BaseExceptionGroup`."""
    if isinstance(error, AgentTurnError):
        return error
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            if (found := first_recoverable_fault(child)) is not None:
                return found
    return None


def is_closed_runtime_turn_race(
    error: BaseException,
    agent: BaseAgent | None = None,
    *,
    workflow_stopping: bool = False,
) -> bool:
    """Return `True` when `error` reflects an agent runtime closed or retired concurrently across an `await` yield."""
    if (
        workflow_stopping
        or not isinstance(error, RuntimeError)
        or isinstance(error, AgentTurnError)
    ):
        return False
    detail = str(error)
    if "This runtime was closed" in detail:
        return True
    if "cannot receive workflow prompts" in detail:
        return agent is None or agent.agent_runtime.closed or agent.state.is_terminal
    return False


def is_missing_native_session_error(error: BaseException) -> bool:
    """Return `True` when `error` indicates a saved native conversation/thread/session ID is absent."""
    detail = str(error).strip()
    return bool(detail and MISSING_NATIVE_SESSION_RE.search(detail))


def is_preempt_interruption_error(typed_error: AgentTurnError) -> bool:
    """Return `True` only when `typed_error` matches a cancellation or transport abort from `preempt_and_steer`."""
    if isinstance(
        typed_error, (AgentQuotaExhaustedError, AgentContextOverflowError, AgentKickedTurnError)
    ):
        return False
    if isinstance(typed_error, AgentNonRetryableTurnError):
        return bool(_PREEMPT_CANCEL_TURN_RE.search(str(typed_error)))
    if isinstance(typed_error, AgentTransientTurnError):
        detail = str(typed_error)
        return not (
            INVALID_API_KEY_RE.search(detail)
            or is_session_auth_expired_error(detail)
            or _GLOBAL_LOCATION_OR_ACCESS_ABORT_RE.search(detail)
        )
    return False


def is_conversation_local_turn_fault(
    error: BaseException,
    *,
    model_verified: bool = False,
    include_exhausted_transient: bool = False,
) -> bool:
    """Return `True` when `error` is scoped to one poisoned conversation rather than global auth, quota, or model configuration."""
    if isinstance(error, (AgentQuotaExhaustedError, AgentKickedTurnError)):
        return False
    if isinstance(error, (AgentStepSubmissionError, AgentContextOverflowError)):
        return True
    detail = str(error).strip()
    if isinstance(error, AgentNonRetryableTurnError):
        if (
            _GLOBAL_LOCATION_OR_ACCESS_ABORT_RE.search(detail)
            or _OPERATOR_INTERACTIVE_ABORT_RE.search(detail)
            or DETERMINISTIC_MODEL_ARG_RE.search(detail)
        ):
            return False
        return bool(model_verified or not INVALID_MODEL_RE.search(detail))
    if include_exhausted_transient and isinstance(error, AgentTransientTurnError):
        if (
            INVALID_API_KEY_RE.search(detail)
            or is_session_auth_expired_error(detail)
            or DETERMINISTIC_MODEL_ARG_RE.search(detail)
        ):
            return False
        if _GLOBAL_LOCATION_OR_ACCESS_ABORT_RE.search(detail):
            return False
        return bool(model_verified or not INVALID_MODEL_RE.search(detail))
    return False


@dataclass(slots=True)
class MemberTurnFaultGuard:
    """Bounded per-slot/worker tracker separating transient backoff from local circuit breaking."""

    transient_streak: int = 0
    local_key: str | None = None
    local_streak: int = 0

    def reset(self) -> None:
        """Clear both transient and local fault streaks after a clean step settlement or kick."""
        self.transient_streak = 0
        self.local_key = None
        self.local_streak = 0

    def should_backoff_transient(self, *, max_attempts: int) -> bool:
        """Increment `transient_streak` and return `True` while below `max(2, max_attempts)`."""
        self.transient_streak += 1
        if self.transient_streak < max(2, max_attempts):
            return True
        self.transient_streak = 0
        return False

    def record_local_fault(self, key: str) -> int:
        """Record one conversation-local turn fault on `key` and return its consecutive streak."""
        self.transient_streak = 0
        if self.local_key == key:
            self.local_streak += 1
        else:
            self.local_key = key
            self.local_streak = 1
        return self.local_streak


async def isolate_local_worker_fault(
    agent: BaseAgent,
    *,
    reason: str,
    arm_turn1_briefing: bool = True,
) -> bool:
    """Archive or purge `agent`'s conversation in place without renaming its seat or killing live leases."""
    from forersi.workflow_runtimes.base_agent import AgentState
    from forersi.workflow_runtimes.handoffs.briefing import write_pending_turn1_briefing

    had_substantive_work = await asyncio.to_thread(agent.has_substantive_work_history)
    bound_nodes = agent.active_usage_node_ids() or agent.temporary_bound_node_ids
    if had_substantive_work:
        try:
            await agent.base_workflow.record_member_turn_usage_async(agent, node_ids=bound_nodes)
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.debug(
                "Failed to record member turn usage before local worker fault isolation for {}: {}",
                agent.get_full_name(),
                exc,
            )
    if agent.state == AgentState.FAILED and not agent.agent_runtime.closed:
        await agent.set_state(AgentState.READY)
    reset_ok = False
    try:
        if had_substantive_work:
            reset_ok = await agent.reset_conversation()
        else:
            async with agent.sync_runtime_system_prompt_across_reset():
                reset_ok = await agent.agent_runtime.discard_unsettled_conversation(
                    rebind_entry_pane=True
                )
    except TURN_RUNTIME_EXCEPTIONS as exc:
        logger.debug(
            "Failed to reset or discard conversation during local worker fault isolation for {}: {}",
            agent.get_full_name(),
            exc,
        )
    if had_substantive_work:
        try:
            await agent.base_workflow.record_member_turn_usage_async(agent, node_ids=bound_nodes)
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.debug(
                "Failed to record member turn usage after local worker fault isolation for {}: {}",
                agent.get_full_name(),
                exc,
            )
    agent.clear_prompt_observation_state()
    if (
        had_substantive_work
        and arm_turn1_briefing
        and agent.role_name != "Checker"
        and not agent.agent_runtime.closed
    ):
        write_pending_turn1_briefing(
            agent.base_workflow.workflow_runtime_directory,
            agent.get_full_name(),
            kind="boundary",
            reason=reason.strip(),
            role=agent.role_name,
            planned=False,
        )
    if agent.state in (AgentState.RUNNING, AgentState.FAILED) and not agent.agent_runtime.closed:
        await agent.set_state(agent.idle_state)
    agent.base_workflow.publish_agent_states()
    return reset_ok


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


def extract_turn_faults(error: BaseException) -> list[AgentTurnError]:
    """Return non-cancelled `AgentTurnError` leaves when `error` holds no other unhandled bugs."""
    if isinstance(error, AgentTurnError):
        return [error]
    if isinstance(error, BaseExceptionGroup):
        collected: list[AgentTurnError] = []
        for child in error.exceptions:
            if isinstance(child, asyncio.CancelledError):
                continue
            nested = extract_turn_faults(child)
            if not nested:
                return []
            collected.extend(nested)
        return collected
    return []


# ------------------------------------------------------------------
# Dirty Git workspace specimen archival and reset on kick
# ------------------------------------------------------------------


def snapshot_git_workspace_patch(
    workspace_path: Path,
    archive_patch_path: Path,
    *,
    base_checkout: Path | None = None,
    base_git_commit: str | None = None,
    base_parent_id: str | None = None,
    max_untracked_file_bytes: int = MAX_SNAPSHOT_UNTRACKED_FILE_BYTES,
    max_untracked_total_bytes: int = MAX_SNAPSHOT_UNTRACKED_TOTAL_BYTES,
) -> bool:
    """Export a lossless workspace diff to `archive_patch_path` with zero real Git index or `HEAD` mutation.

    Compatible with linked `git worktree` checkouts (where `.git` is a regular file), standalone
    Git repositories, and non-Git directories. Uses a fresh temporary `GIT_INDEX_FILE` populated via
    `git read-tree` plus bounded untracked files so subsequent probe file deletions never leave `AD`
    entries in the live workspace index.
    """
    resolved = workspace_path.expanduser().resolve()
    if not resolved.is_dir():
        return False
    archive_target = archive_patch_path.expanduser().resolve()

    if not (resolved / ".git").exists():
        checkout_populated = is_populated_checkout_directory(resolved)
        if base_checkout is not None and base_checkout.expanduser().is_dir():
            status_hdr, diff_blocks, added_paths = collect_directory_fallback_diff(
                resolved,
                valid_base_checkout=base_checkout.expanduser().resolve(),
                base_parent_id=base_parent_id,
                checkout_is_populated=checkout_populated,
            )
        else:
            with tempfile.TemporaryDirectory(prefix="forersi-empty-base-") as empty_dir:
                status_hdr, diff_blocks, added_paths = collect_directory_fallback_diff(
                    resolved,
                    valid_base_checkout=Path(empty_dir).resolve(),
                    base_parent_id=base_parent_id,
                    checkout_is_populated=checkout_populated,
                )
        if not diff_blocks and not added_paths:
            return False
        archive_target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        assemble_and_write_patch(
            resolved,
            archive_target,
            status_header=status_hdr,
            diff_blocks=diff_blocks,
            untracked_rel_paths=added_paths,
        )
        return archive_target.is_file()

    base_env = clean_git_subprocess_env()
    head_rev = resolve_git_head(resolved)
    verified_base: str | None = None
    if base_git_commit and base_git_commit.strip():
        candidate_commit = base_git_commit.strip()
        with suppress(OSError, subprocess.SubprocessError):
            check_commit = run_git(
                resolved,
                ["cat-file", "-e", f"{candidate_commit}^{{commit}}"],
                env=base_env,
                timeout=5,
            )
            if check_commit.returncode == 0:
                verified_base = candidate_commit

    extra_paths = collect_validated_extra_paths(
        resolved,
        has_head=(head_rev is not None),
        base_env=base_env,
        max_untracked_file_bytes=max_untracked_file_bytes,
        max_untracked_total_bytes=max_untracked_total_bytes,
        skip_oversized=True,
    ).extra_paths
    diff_target = verified_base or head_rev or EMPTY_GIT_TREE_SHA

    try:
        with tempfile.TemporaryDirectory(prefix="forersi-patch-index-") as temp_dir:
            index_env = {**base_env, "GIT_INDEX_FILE": str(Path(temp_dir) / "index")}
            if head_rev is not None:
                run_git(resolved, ["read-tree", head_rev], env=index_env, timeout=30, check=True)
                run_git(resolved, ["add", "-u"], env=index_env, timeout=60, check=True)
            else:
                run_git(resolved, ["read-tree", "--empty"], env=index_env, timeout=15, check=True)
            if extra_paths:
                encoded_paths = b"\x00".join(
                    rel_path.encode("utf-8", errors="surrogateescape") for rel_path in extra_paths
                )
                run_git(
                    resolved,
                    ["add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"],
                    git_flags=("--literal-pathspecs",),
                    input_bytes=encoded_paths,
                    env=index_env,
                    timeout=60,
                    check=True,
                    binary=True,
                )
            diff_res = run_git(
                resolved,
                ["diff", "--binary", "--no-ext-diff", "--cached", diff_target],
                git_flags=("-c", "core.quotepath=false", "-c", "core.autocrlf=false"),
                env=index_env,
                timeout=60,
                binary=True,
            )
    except (OSError, subprocess.SubprocessError):
        return False

    if diff_res.returncode != 0 or not diff_res.stdout:
        return False
    archive_target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_bytes(archive_target, diff_res.stdout)
    return True


def archive_and_reset_git_workspace(
    workspace_path: Path,
    archive_patch_path: Path | None = None,
    *,
    base_checkout: Path | None = None,
    base_git_commit: str | None = None,
) -> bool:
    """Export any dirty diff from `workspace_path` to `archive_patch_path`, then reset to `HEAD`.

    Called off the event loop by `BaseAgent.kick_and_respawn`. Uses `snapshot_git_workspace_patch`
    over a temporary `GIT_INDEX_FILE` before `git reset --hard HEAD` and `git clean -fdx` restore
    a clean checkout.
    """
    resolved = workspace_path.expanduser().resolve()
    if not resolved.is_dir():
        return False
    if archive_patch_path is not None:
        snapshot_git_workspace_patch(
            resolved,
            archive_patch_path,
            base_checkout=base_checkout,
            base_git_commit=base_git_commit,
        )
    if not (resolved / ".git").exists():
        return False
    base_env = clean_git_subprocess_env()
    reset_res = run_git(resolved, ["reset", "--hard", "HEAD"], env=base_env)
    clean_res = run_git(resolved, ["clean", "-fdx"], env=base_env)
    return reset_res.returncode == 0 and clean_res.returncode == 0
