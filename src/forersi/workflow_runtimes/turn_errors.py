# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Agent turn fault taxonomy, error classification, and workspace specimen archival on kick."""

from __future__ import annotations

import re
from pathlib import Path
from subprocess import CalledProcessError
from typing import TYPE_CHECKING

import httpx2
from websockets.exceptions import WebSocketException

from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.turn1_briefing import KickDirective
from forersi.workflow_runtimes.workspace_provisioning import run_git

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "BURST_RATE_LIMIT_RE",
    "CONTEXT_OVERFLOW_RE",
    "GENERIC_QUOTA_EXCEEDED_RE",
    "INVALID_API_KEY_RE",
    "INVALID_MODEL_RE",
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
    "AgentTransientTurnError",
    "AgentTurnError",
    "archive_and_reset_git_workspace",
    "classify_turn_error",
    "extract_quota_errors",
    "first_recoverable_fault",
]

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
    r"|does not have an eligible [^\n]{1,60} plan\b"
    r"|(?:you(?:'ve|\u2019ve| have) )?hit your (?:usage )?limit"
    r"|(?:you(?:'ve|\u2019ve| have) )?reached (?:your |today(?:'s|\u2019s) )?(?:daily |weekly |monthly )?[^\n]{0,60}\b(?:allowance|limit)\b"
    r"|\ballowance[_ ](?:reached|exhausted|exceeded)\b"
    r"|\b(?:tokens|requests|usage|allowance) per (?:month|week|day)\b"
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
    r"|do not have access to (?:the )?model\b"
    r"|\bis not available on the [^\n]{1,60} plan\b",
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

    def __init__(self, message: str, *, agent: BaseAgent | None = None) -> None:
        """Record `message` and the exhausted `agent` instance for role-slot failover."""
        super().__init__(message)
        self.agent = agent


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


# ------------------------------------------------------------------
# Dirty Git workspace specimen archival and reset on kick
# ------------------------------------------------------------------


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
