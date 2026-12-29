# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Opt-in 5-state resident `Coordinator` event loop, cross-process event bus, and uncapped register.

Drives the single continuous operator-facing `Coordinator` conversation (`operator_chat_owned=True`)
for workflows declaring `uses_resident_coordinator = True` (when `attached_parent is None`):

    PARSE_TASK (initial `--task` or `subworkflow_reparse_task`; skipped at 0 tokens when pre-seeded)
        --> RESIDENT_WATCH (0-token sleep on in-process `asyncio.Event` + cross-process `coordinator_events.jsonl`)
            +-- intent_notice ---------> mirror to Coordinator inbox & relay to active team (0 LLM tokens)
            +-- escalation_request ----> ARBITRATE_ESCALATION (`complete_escalation_arbitration`)
            +-- checkpoint_review -----> REVIEW_CHECKPOINT (`complete_checkpoint_review`)
            +-- closeout_request ------> VERIFY_CLOSEOUT (`complete_closeout_verification`)
            +-- 60s operator-idle + post-compaction high-water --> lossless `Turn1Briefing` auto-rotation

Courtesy yield invariant:
    Before dispatching any background `ARBITRATE_ESCALATION`, `REVIEW_CHECKPOINT`, or
    `VERIFY_CLOSEOUT` turn, checks optional `is_operator_turn_busy()` and terminal pane
    `last_input_unix_ms` (yielding until `>= 25s` of operator input quietude) so background turns
    never collide with live human typing in the Coordinator pane.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from forersi.agent_runtimes.usage.summary import format_token_count, format_usd
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import exclusive_file_lock, write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    compute_oversight_spend_breakdown,
    format_oversight_split_clause,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.status_header import build_session_overview
from forersi.workflow_runtimes.runtime.operator_lifecycle import (
    poll_workflow_operator_chat_lifecycle,
)
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls, StateGraph, StepSpec

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

_COORDINATOR_EVENTS_FILENAME = "coordinator_events.jsonl"
_COORDINATOR_REGISTER_FILENAME = "coordinator_register.md"
_COURTESY_INPUT_QUIET_SECONDS = 25.0
_AUTO_ROTATE_IDLE_SECONDS = 60.0
_EVENT_POLL_INTERVAL_SECONDS = 2.0
_MAX_EVENT_REENQUEUE_ATTEMPTS = 3
_EVENT_REENQUEUE_BACKOFF_BASE_SECONDS = 5.0
_EVENT_REENQUEUE_BACKOFF_MAX_SECONDS = 60.0

type CoordinatorEventKind = Literal[
    "intent_notice",
    "escalation_request",
    "checkpoint_review",
    "closeout_request",
]


class CoordinatorStep(StrEnum):
    """5-state resident `Coordinator` lifecycle anchored on zero-token `RESIDENT_WATCH`."""

    PARSE_TASK = "parse_task"
    RESIDENT_WATCH = "resident_watch"
    ARBITRATE_ESCALATION = "arbitrate_escalation"
    REVIEW_CHECKPOINT = "review_checkpoint"
    VERIFY_CLOSEOUT = "verify_closeout"


class CoordinatorEvent(BaseModel):
    """Durable cross-process event queued in `<session>/runtime/workflow/coordinator_events.jsonl`."""

    model_config = ConfigDict(extra="ignore")

    event_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    kind: CoordinatorEventKind
    source: str = "workflow"
    summary: str
    candidate_id: str | None = None
    coalesce_key: str = ""
    relay_to_team: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    retry_count: int = 0
    not_before_epoch: float = 0.0
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
    )


def build_coordinator_state_graph(
    workflow_name: str = "workflow",
) -> StateGraph[CoordinatorStep]:
    """Build the 5-state WF-net `StateGraph` for workflows opting into `uses_resident_coordinator`."""
    prefix = workflow_name.strip() or "workflow"
    return StateGraph(
        f"{prefix}/coordinator",
        (
            StepSpec(
                state=CoordinatorStep.PARSE_TASK,
                purpose="Parse initial `--task` into `TaskSubmission`, `shared/operator_intent.md`, and role allocations.",
                template="coordinator/parse_task.j2",
                exit_tools=frozenset({"submit_task"}),
                allowed_next=frozenset({CoordinatorStep.RESIDENT_WATCH}),
            ),
            StepSpec(
                state=CoordinatorStep.RESIDENT_WATCH,
                purpose="Zero-token event watch over `asyncio.Event` and cross-process `coordinator_events.jsonl`.",
                template=None,
                exit_tools=frozenset(),
                allowed_next=frozenset(
                    {
                        CoordinatorStep.RESIDENT_WATCH,
                        CoordinatorStep.ARBITRATE_ESCALATION,
                        CoordinatorStep.REVIEW_CHECKPOINT,
                        CoordinatorStep.VERIFY_CLOSEOUT,
                    }
                ),
            ),
            StepSpec(
                state=CoordinatorStep.ARBITRATE_ESCALATION,
                purpose="Arbitrate a genuine user-intent ambiguity or cross-layer escalation against primary evidence.",
                template="coordinator/arbitrate_escalation.j2",
                exit_tools=frozenset({"complete_escalation_arbitration"}),
                allowed_next=frozenset(
                    {
                        CoordinatorStep.RESIDENT_WATCH,
                        CoordinatorStep.VERIFY_CLOSEOUT,
                    }
                ),
            ),
            StepSpec(
                state=CoordinatorStep.REVIEW_CHECKPOINT,
                purpose="Audit stage foundation or frontier promotion alignment against original user intent and budget.",
                template="coordinator/review_checkpoint.j2",
                exit_tools=frozenset({"complete_checkpoint_review"}),
                allowed_next=frozenset(
                    {
                        CoordinatorStep.RESIDENT_WATCH,
                        CoordinatorStep.VERIFY_CLOSEOUT,
                    }
                ),
            ),
            StepSpec(
                state=CoordinatorStep.VERIFY_CLOSEOUT,
                purpose="Audit raw deliverables on disk against user intent before running final closeout hooks and `TaskStop`.",
                template="coordinator/verify_closeout.j2",
                exit_tools=frozenset({"complete_closeout_verification"}),
                allowed_next=frozenset({CoordinatorStep.RESIDENT_WATCH}),
            ),
        ),
        reset_origins=frozenset({CoordinatorStep.RESIDENT_WATCH}),
    )


def _build_coordinator_step_tools() -> tuple[
    ExpectedToolCalls,
    ExpectedToolCalls,
    ExpectedToolCalls,
]:
    """Derive resident coordinator step tool specs without exposing a module-level `StateGraph`."""
    template_graph = build_coordinator_state_graph("coordinator")
    return (
        template_graph.get(CoordinatorStep.ARBITRATE_ESCALATION).expected_tool_calls(),
        template_graph.get(CoordinatorStep.REVIEW_CHECKPOINT).expected_tool_calls(),
        template_graph.get(CoordinatorStep.VERIFY_CLOSEOUT).expected_tool_calls(),
    )


(
    _ARBITRATE_ESCALATION_TOOLS,
    _REVIEW_CHECKPOINT_TOOLS,
    _VERIFY_CLOSEOUT_TOOLS,
) = _build_coordinator_step_tools()

__all__ = [
    "CoordinatorEvent",
    "CoordinatorEventKind",
    "CoordinatorStep",
    "build_coordinator_state_graph",
    "coordinator_events_path",
    "enqueue_coordinator_event",
    "pop_coordinator_events",
    "run_resident_coordinator_loop",
    "write_coordinator_register",
]


# ------------------------------------------------------------------
# Cross-process `coordinator_events.jsonl` queue & uncapped register
# ------------------------------------------------------------------


def coordinator_events_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/coordinator_events.jsonl`."""
    return (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / _COORDINATOR_EVENTS_FILENAME
    )


def _coordinator_register_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/coordinator_register.md`."""
    return (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / _COORDINATOR_REGISTER_FILENAME
    )


def _coordinator_events_lock_path(session_directory: Path) -> Path:
    """Return the exclusive lock file guarding concurrent RMW on `coordinator_events.jsonl`."""
    queue_file = coordinator_events_path(session_directory)
    return queue_file.with_name(f".{_COORDINATOR_EVENTS_FILENAME}.lock")


def _read_coordinator_events_file(
    queue_file: Path,
    *,
    strict_io: bool,
) -> list[CoordinatorEvent]:
    """Read `CoordinatorEvent` rows from `queue_file`, tolerating corrupt bytes and lines.

    When `strict_io=True` (used inside locked RMW mutations), any `OSError` reading an existing
    queue file propagates so callers fail closed instead of overwriting queued events with an
    empty list. Invalid UTF-8 bytes are replaced per-line so a single corrupted byte never crashes
    the resident Coordinator loop.
    """
    try:
        raw_bytes = queue_file.read_bytes()
    except FileNotFoundError:
        return []
    except OSError as error:
        if strict_io:
            raise
        logger.warning("Failed to read coordinator events file {}: {}", queue_file, error)
        return []
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    events: list[CoordinatorEvent] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            events.append(CoordinatorEvent.model_validate_json(stripped))
        except ValueError as error:
            logger.warning(
                "Skipping malformed coordinator event at {}:{} ({})",
                queue_file,
                line_no,
                error,
            )
    return events


def _read_pending_coordinator_events(session_directory: Path) -> list[CoordinatorEvent]:
    """Read pending `CoordinatorEvent` rows from `coordinator_events.jsonl` in FIFO order."""
    return _read_coordinator_events_file(
        coordinator_events_path(session_directory),
        strict_io=False,
    )


def _write_coordinator_events_atomic(
    session_directory: Path,
    events: Sequence[CoordinatorEvent],
) -> Path | None:
    """Atomically rewrite or unlink `coordinator_events.jsonl` using a unique temp file."""
    queue_file = coordinator_events_path(session_directory)
    if not events:
        with suppress(OSError):
            queue_file.unlink(missing_ok=True)
        return None
    serialized = "".join(event.model_dump_json() + "\n" for event in events)
    write_private_text(queue_file, serialized)
    return queue_file


def enqueue_coordinator_event(
    session_directory: Path,
    *,
    kind: CoordinatorEventKind,
    summary: str,
    source: str = "workflow",
    candidate_id: str | None = None,
    coalesce_key: str = "",
    relay_to_team: bool = True,
    metadata: Mapping[str, Any] | None = None,
    retry_count: int = 0,
    not_before_epoch: float = 0.0,
) -> Path | None:
    """Append or coalesce one durable `CoordinatorEvent` into `coordinator_events.jsonl`."""
    cleaned_summary = summary.strip()
    if not cleaned_summary:
        return None
    effective_key = coalesce_key.strip()
    new_event = CoordinatorEvent(
        kind=kind,
        source=source.strip() or "workflow",
        summary=cleaned_summary,
        candidate_id=candidate_id.strip() if candidate_id and candidate_id.strip() else None,
        coalesce_key=effective_key,
        relay_to_team=relay_to_team,
        metadata=dict(metadata) if metadata else {},
        retry_count=max(0, int(retry_count)),
        not_before_epoch=max(0.0, float(not_before_epoch)),
    )
    queue_file = coordinator_events_path(session_directory)
    with exclusive_file_lock(_coordinator_events_lock_path(session_directory)):
        try:
            existing = _read_coordinator_events_file(queue_file, strict_io=True)
        except OSError as error:
            logger.warning(
                "Aborting enqueue of coordinator event `{}` because {} could not be read: {}",
                kind,
                queue_file,
                error,
            )
            return None
        if effective_key:
            existing = [
                ev for ev in existing if not (ev.kind == kind and ev.coalesce_key == effective_key)
            ]
        existing.append(new_event)
        return _write_coordinator_events_atomic(session_directory, existing)


def pop_coordinator_events(
    session_directory: Path,
    *,
    kind: CoordinatorEventKind,
    coalesce_all_of_kind: bool = False,
    only_ready: bool = False,
    now_epoch: float | None = None,
) -> list[CoordinatorEvent]:
    """Atomically pop one (or all matching) `CoordinatorEvent` rows of `kind` from disk."""
    cutoff = time.time() if now_epoch is None else now_epoch
    queue_file = coordinator_events_path(session_directory)
    with exclusive_file_lock(_coordinator_events_lock_path(session_directory)):
        try:
            existing = _read_coordinator_events_file(queue_file, strict_io=True)
        except OSError as error:
            logger.warning(
                "Aborting pop of coordinator events `{}` because {} could not be read: {}",
                kind,
                queue_file,
                error,
            )
            return []
        if not existing:
            return []
        popped: list[CoordinatorEvent] = []
        remaining: list[CoordinatorEvent] = []
        for ev in existing:
            ready = (not only_ready) or (ev.not_before_epoch <= cutoff)
            if ev.kind == kind and ready and (coalesce_all_of_kind or not popped):
                popped.append(ev)
            else:
                remaining.append(ev)
        if popped:
            _write_coordinator_events_atomic(session_directory, remaining)
        return popped


def _requeue_failed_coordinator_batch(
    session_directory: Path,
    batch: Sequence[CoordinatorEvent],
    *,
    reason: str,
) -> bool:
    """Re-enqueue `batch` with exponential backoff up to `_MAX_EVENT_REENQUEUE_ATTEMPTS`.

    Returns `True` when at least one event remained within retry budget and was re-queued, or
    `False` when every event in `batch` exhausted `_MAX_EVENT_REENQUEUE_ATTEMPTS`.
    """
    now = time.time()
    requeued_any = False
    for ev in batch:
        next_retry = ev.retry_count + 1
        if next_retry > _MAX_EVENT_REENQUEUE_ATTEMPTS:
            logger.warning(
                "Dropping resident Coordinator event {} (`{}`) after {} failed attempts ({}).",
                ev.event_id,
                ev.kind,
                _MAX_EVENT_REENQUEUE_ATTEMPTS,
                reason,
            )
            continue
        delay = min(
            _EVENT_REENQUEUE_BACKOFF_MAX_SECONDS,
            _EVENT_REENQUEUE_BACKOFF_BASE_SECONDS * (2 ** (next_retry - 1)),
        ) * random.uniform(0.80, 1.25)
        logger.warning(
            "Re-enqueueing resident Coordinator event {} (`{}`) after {} "
            "(retry {}/{}, backoff {:.1f}s).",
            ev.event_id,
            ev.kind,
            reason,
            next_retry,
            _MAX_EVENT_REENQUEUE_ATTEMPTS,
            delay,
        )
        if (
            enqueue_coordinator_event(
                session_directory,
                kind=ev.kind,
                source=ev.source,
                summary=ev.summary,
                candidate_id=ev.candidate_id,
                coalesce_key=ev.coalesce_key,
                relay_to_team=ev.relay_to_team,
                metadata=ev.metadata,
                retry_count=next_retry,
                not_before_epoch=now + delay,
            )
            is not None
        ):
            requeued_any = True
    return requeued_any


def write_coordinator_register(
    workflow: TaskPoolWorkflow,
    *,
    active_state: CoordinatorStep,
    recent_decisions: Sequence[str] = (),
    open_watchpoints: Sequence[str] = (),
) -> Path:
    """Write `<session>/runtime/workflow/coordinator_register.md` in place without byte/line caps."""
    session_dir = workflow.session_directory
    register_file = _coordinator_register_path(session_dir)
    register_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    items = (
        workflow.exploration_pool.list()
        if not workflow.exploration_pool.read_only
        or (session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
        else []
    )
    eff_budget = resolve_effective_session_budget_and_usage(
        session_dir,
        own_usage=workflow.cached_usage_summary,
        active_seconds=workflow.task.elapsed_seconds,
    )
    spend_split = compute_oversight_spend_breakdown(session_dir, eff_budget.own_usage)
    intent_path = workflow.shared_directory / "operator_intent.md"
    profile_path = workflow.shared_directory / "target_profile.md"
    runbook_path = workflow.shared_directory / "experiment_runbook.md"

    rev = workflow.task.current_task
    goal_line = (
        " ".join(rev.task_submission.goal.split())
        if rev is not None and rev.task_submission.goal
        else "(awaiting initial task)"
    )
    stop_conds = list(rev.task_submission.constraints.stop_conditions) if rev is not None else []

    mature_non_base = [
        it for it in items if it.exploration_id != BASELINE_ID and it.status == "mature"
    ]
    retired_non_base = [
        it for it in items if it.exploration_id != BASELINE_ID and it.status == "retired"
    ]
    baseline_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)

    budget_cap = (
        f" / {format_usd(eff_budget.budgets.cost_budget)}"
        if eff_budget.budgets.cost_budget is not None
        else ""
    )
    coupled_tag = (
        f" (coupled outer+inner authoritative owner: `{eff_budget.authoritative_session_directory.name}`)"
        if eff_budget.is_coupled
        else ""
    )

    lines: list[str] = [
        f"# Resident Coordinator Register (`{session_dir.name}`)",
        "",
        "## Live State & Charter Anchors",
        f"- Coordinator state: `{active_state.value}`",
        f"- Updated at (UTC): `{datetime.now(UTC).isoformat()}`",
        f"- Task revision: `{rev.revision_number if rev is not None else 0}` — {goal_line}",
        f"- Stop conditions: {', '.join(f'`{c}`' for c in stop_conds) if stop_conds else '(open-ended deliverable closeout)'}",
        f"- Authoritative operator intent: `{intent_path}` ({'present' if intent_path.is_file() else 'missing'})",
        f"- Target profile / experiment runbook: `{profile_path.name}`={'ready' if profile_path.is_file() else 'pending'}, `{runbook_path.name}`={'ready' if runbook_path.is_file() else 'pending'}",
        "",
        "## Merged Budget & Spend Ledger",
        f"- Effective elapsed runtime: `{eff_budget.effective_elapsed_seconds:.0f}s`"
        + (
            f" / `{eff_budget.budgets.time_budget:.0f}s`"
            if eff_budget.budgets.time_budget is not None
            else ""
        ),
        f"- Effective spend: `{format_usd(eff_budget.combined_usage.total.cost_usd)}`{budget_cap} "
        f"(`{format_token_count(eff_budget.combined_usage.total.total_tokens)}` tokens){coupled_tag}",
        f"- {format_oversight_split_clause(spend_split)}",
        "",
        "## Exploration & Deliverable Progress",
        f"- Baseline `#0`: `{baseline_item.status if baseline_item is not None else 'unregistered'}`",
        f"- Settled candidates: `{len(mature_non_base)}` mature promoted, `{len(retired_non_base)}` retired, `{len(items)}` total nodes",
    ]

    if open_watchpoints:
        lines.extend(["", "## Open Watchpoints & Acceptance Checks"])
        for wp in open_watchpoints:
            lines.append(f"- {wp}")

    if recent_decisions:
        lines.extend(["", "## Coordinator Arbitration, Checkpoint & Closeout Log"])
        for entry in recent_decisions:
            lines.append(f"- {entry}")

    write_private_text(register_file, "\n".join(lines).rstrip() + "\n")
    return register_file


# ------------------------------------------------------------------
# Courtesy operator-input yield & resident event-driven loop
# ------------------------------------------------------------------


async def _query_coordinator_courtesy_state(
    coordinator: BaseCoordinatorAgent,
) -> tuple[bool, float | None]:
    """Return `(is_operator_busy, seconds_since_last_input)` using optional runtime/terminal hooks."""
    runtime = coordinator.agent_runtime
    busy = False
    busy_fn = getattr(runtime, "is_operator_turn_busy", None)
    if callable(busy_fn):
        with suppress(Exception):
            busy = bool(busy_fn())

    now_ms = int(time.time() * 1000)
    last_input_ms = 0
    editor_ms = getattr(runtime, "last_editor_change_unix_ms", 0)
    if isinstance(editor_ms, int | float) and editor_ms > 0:
        last_input_ms = max(last_input_ms, int(editor_ms))

    pane_id = str(getattr(runtime, "pane_id", "") or "").strip()
    session_name = coordinator.workflow.session_directory.name
    if pane_id and getattr(runtime, "workspace_id", ""):
        with suppress(Exception):
            from forersi.utils.terminal import terminal_session_snapshot

            snapshot = await terminal_session_snapshot(session_name)
            raw_panes = snapshot.get("panes") if isinstance(snapshot, Mapping) else None
            if isinstance(raw_panes, Sequence):
                for pane in raw_panes:
                    pane_entry_id = (
                        pane.get("pane_id") or pane.get("id")
                        if isinstance(pane, Mapping)
                        else getattr(pane, "id", None)
                    )
                    if str(pane_entry_id or "") == pane_id:
                        pane_input_ms = (
                            pane.get("last_input_unix_ms", 0)
                            if isinstance(pane, Mapping)
                            else getattr(pane, "last_input_unix_ms", 0)
                        )
                        if isinstance(pane_input_ms, int | float) and pane_input_ms > 0:
                            last_input_ms = max(last_input_ms, int(pane_input_ms))
                        break

    if last_input_ms <= 0:
        return busy, None
    elapsed_sec = max(0.0, (now_ms - last_input_ms) / 1000.0)
    return busy, elapsed_sec


async def run_resident_coordinator_loop(
    workflow: TaskPoolWorkflow,
    coordinator: BaseCoordinatorAgent,
) -> None:
    """Drive the 5-state resident `Coordinator` loop from `PARSE_TASK` through `VERIFY_CLOSEOUT`."""
    graph = build_coordinator_state_graph(workflow.workflow_name)
    state = CoordinatorStep.PARSE_TASK
    needs_parse = workflow.config.task is not None and (
        workflow.task.current_task is None
        or bool(getattr(workflow, "subworkflow_reparse_task", False))
    )
    await coordinator.receive_task()
    state = graph.validate_transition(
        state,
        CoordinatorStep.RESIDENT_WATCH,
        trigger="submit_task" if needs_parse else "preseeded_or_resumed_task",
    ).next_state
    write_coordinator_register(
        workflow,
        active_state=state,
        recent_decisions=tuple(workflow.coordinator_decision_log),
        open_watchpoints=tuple(workflow.coordinator_open_watchpoints),
    )

    while not workflow.shutting_down and not workflow.stop_requested.is_set():
        if workflow.active_event.is_set():
            break
        activate_wait = asyncio.create_task(workflow.active_event.wait())
        stop_wait = asyncio.create_task(workflow.stop_requested.wait())
        done, pending = await asyncio.wait(
            {activate_wait, stop_wait},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.gather(*pending, return_exceptions=True)
        if stop_wait in done:
            return

    while (
        not workflow.shutting_down
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        # Re-hydrate any crash/pause-interrupted closeout verification directly from checkpoint.
        if workflow.has_pending_closeout_request():
            pending_events = await asyncio.to_thread(
                _read_pending_coordinator_events, workflow.session_directory
            )
            if not any(ev.kind == "closeout_request" for ev in pending_events):
                try:
                    await asyncio.to_thread(
                        enqueue_coordinator_event,
                        workflow.session_directory,
                        kind="closeout_request",
                        source="resume_recovery",
                        candidate_id=workflow.pending_closeout_candidate_id(),
                        coalesce_key="active_closeout",
                        summary=workflow.describe_pending_closeout_request(),
                    )
                except (OSError, TimeoutError) as lock_err:
                    logger.warning(
                        "Failed to re-hydrate closeout coordinator event due to queue lock/IO error: {}",
                        lock_err,
                    )

        # 1. Evaluate zero-token workflow hysteresis triggers (e.g., sustained team-ratio imbalance).
        with suppress(Exception):
            await workflow.maybe_emit_periodic_coordinator_events()

        # 2. Drain zero-token `intent_notice` events immediately without interrupting the operator.
        try:
            intent_events = await asyncio.to_thread(
                pop_coordinator_events,
                workflow.session_directory,
                kind="intent_notice",
                coalesce_all_of_kind=True,
            )
        except (OSError, TimeoutError) as lock_err:
            logger.warning(
                "Skipping intent_notice drain tick due to coordinator queue lock/IO error: {}",
                lock_err,
            )
            intent_events = []
        for ev in intent_events:
            coordinator.deliver_inbox_message(
                ev.summary,
                sender=ev.source,
                coalesce_key=ev.coalesce_key or None,
            )
            if ev.relay_to_team:
                await workflow.relay_operator_intent_update(
                    ev.summary,
                    sender=ev.source,
                )

        now_epoch = time.time()
        pending_events = await asyncio.to_thread(
            _read_pending_coordinator_events, workflow.session_directory
        )
        ready_events = [ev for ev in pending_events if ev.not_before_epoch <= now_epoch]
        next_kind: CoordinatorEventKind | None = None
        for priority_kind in (
            "closeout_request",
            "escalation_request",
            "checkpoint_review",
        ):
            if any(ev.kind == priority_kind for ev in ready_events):
                next_kind = priority_kind  # type: ignore[assignment]
                break

        if next_kind is not None:
            is_busy, secs_since_input = await _query_coordinator_courtesy_state(coordinator)
            if is_busy or (
                secs_since_input is not None and secs_since_input < _COURTESY_INPUT_QUIET_SECONDS
            ):
                await asyncio.sleep(1.0)
                continue

            coalesce_batch = next_kind in ("checkpoint_review", "closeout_request")
            try:
                batch = await asyncio.to_thread(
                    pop_coordinator_events,
                    workflow.session_directory,
                    kind=next_kind,
                    coalesce_all_of_kind=coalesce_batch,
                    only_ready=True,
                    now_epoch=now_epoch,
                )
            except (OSError, TimeoutError) as lock_err:
                logger.warning(
                    "Deferring `{}` dispatch due to coordinator queue lock/IO error: {}",
                    next_kind,
                    lock_err,
                )
                await asyncio.sleep(1.0)
                continue
            if not batch:
                continue

            target_state = (
                CoordinatorStep.VERIFY_CLOSEOUT
                if next_kind == "closeout_request"
                else (
                    CoordinatorStep.ARBITRATE_ESCALATION
                    if next_kind == "escalation_request"
                    else CoordinatorStep.REVIEW_CHECKPOINT
                )
            )
            state = graph.validate_transition(
                state,
                target_state,
                trigger=next_kind,
            ).next_state
            write_coordinator_register(
                workflow,
                active_state=state,
                recent_decisions=tuple(workflow.coordinator_decision_log),
                open_watchpoints=tuple(workflow.coordinator_open_watchpoints),
            )

            try:
                await _dispatch_coordinator_event_turn(
                    workflow,
                    coordinator,
                    step=state,
                    events=batch,
                )
            except AgentKickedTurnError as kicked_err:
                try:
                    requeued = await asyncio.to_thread(
                        _requeue_failed_coordinator_batch,
                        workflow.session_directory,
                        batch,
                        reason=f"kicked turn ({kicked_err})",
                    )
                except (OSError, TimeoutError) as lock_err:
                    logger.warning("Failed to re-enqueue kicked coordinator events: {}", lock_err)
                    requeued = False
                if not requeued and target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                    raise
            except AgentQuotaExhaustedError as quota_err:
                if await coordinator.try_recover_coordinator_quota(quota_err):
                    try:
                        requeued = await asyncio.to_thread(
                            _requeue_failed_coordinator_batch,
                            workflow.session_directory,
                            batch,
                            reason="quota recovery failover",
                        )
                    except (OSError, TimeoutError) as lock_err:
                        logger.warning(
                            "Failed to re-enqueue coordinator events after quota recovery: {}",
                            lock_err,
                        )
                        requeued = False
                    if not requeued and target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                        raise
                elif target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                    for ev in batch:
                        with suppress(OSError, TimeoutError):
                            await asyncio.to_thread(
                                enqueue_coordinator_event,
                                workflow.session_directory,
                                kind=ev.kind,
                                source=ev.source,
                                summary=ev.summary,
                                candidate_id=ev.candidate_id,
                                coalesce_key=ev.coalesce_key,
                                relay_to_team=ev.relay_to_team,
                                metadata=ev.metadata,
                            )
                    raise
                else:
                    logger.warning(
                        "Resident Coordinator quota exhausted during non-blocking `{}`; returning to RESIDENT_WATCH: {}",
                        target_state.value,
                        quota_err,
                    )
            except TURN_RUNTIME_EXCEPTIONS as turn_err:
                if target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                    for ev in batch:
                        with suppress(OSError, TimeoutError):
                            await asyncio.to_thread(
                                enqueue_coordinator_event,
                                workflow.session_directory,
                                kind=ev.kind,
                                source=ev.source,
                                summary=ev.summary,
                                candidate_id=ev.candidate_id,
                                coalesce_key=ev.coalesce_key,
                                relay_to_team=ev.relay_to_team,
                                metadata=ev.metadata,
                            )
                    raise
                logger.warning(
                    "Resident Coordinator background turn `{}` failed; returning to RESIDENT_WATCH: {}",
                    target_state.value,
                    turn_err,
                )
            finally:
                state = graph.validate_transition(
                    state,
                    CoordinatorStep.RESIDENT_WATCH,
                    trigger="turn_settled",
                ).next_state
                write_coordinator_register(
                    workflow,
                    active_state=state,
                    recent_decisions=tuple(workflow.coordinator_decision_log),
                    open_watchpoints=tuple(workflow.coordinator_open_watchpoints),
                )
            continue

        # 2. Idle overnight lossless auto-rotation at post-compaction high-water mark (60s quiet).
        await _maybe_auto_rotate_idle_coordinator(workflow, coordinator)

        # 3. Zero-token sleep until in-process wake, stop signal, or cross-process file poll.
        workflow.coordinator_wake_event.clear()
        sleep_now = time.time()
        queued_now = await asyncio.to_thread(
            _read_pending_coordinator_events, workflow.session_directory
        )
        if any(ev.not_before_epoch <= sleep_now for ev in queued_now):
            continue
        sleep_timeout = _EVENT_POLL_INTERVAL_SECONDS
        if queued_now:
            earliest_ready = min(ev.not_before_epoch for ev in queued_now)
            sleep_timeout = min(
                _EVENT_POLL_INTERVAL_SECONDS,
                max(0.2, earliest_ready - sleep_now),
            )
        wake_task = asyncio.create_task(workflow.coordinator_wake_event.wait())
        stop_task = asyncio.create_task(workflow.stop_requested.wait())
        task_stop_task = asyncio.create_task(workflow.task.wait_for_stop())
        _, pending = await asyncio.wait(
            {wake_task, stop_task, task_stop_task},
            timeout=sleep_timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for pending_task in pending:
            pending_task.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.gather(*pending, return_exceptions=True)


async def _dispatch_coordinator_event_turn(
    workflow: TaskPoolWorkflow,
    coordinator: BaseCoordinatorAgent,
    *,
    step: CoordinatorStep,
    events: Sequence[CoordinatorEvent],
) -> None:
    """Render and execute one resident `Coordinator` state-graph step (`ARBITRATE`, `CHECKPOINT`, `CLOSEOUT`)."""
    template_map: dict[CoordinatorStep, tuple[str, ExpectedToolCalls, str]] = {
        CoordinatorStep.ARBITRATE_ESCALATION: (
            "coordinator/arbitrate_escalation.j2",
            _ARBITRATE_ESCALATION_TOOLS,
            "Submit your arbitration decision via `complete_escalation_arbitration`.",
        ),
        CoordinatorStep.REVIEW_CHECKPOINT: (
            "coordinator/review_checkpoint.j2",
            _REVIEW_CHECKPOINT_TOOLS,
            "Submit your stage checkpoint assessment via `complete_checkpoint_review`.",
        ),
        CoordinatorStep.VERIFY_CLOSEOUT: (
            "coordinator/verify_closeout.j2",
            _VERIFY_CLOSEOUT_TOOLS,
            "Inspect the primary deliverables on disk and submit your verdict via `complete_closeout_verification`.",
        ),
    }
    template_name, expected_tools, retry_hint = template_map[step]
    latest_event = events[-1]
    candidate_id = latest_event.candidate_id or workflow.pending_closeout_candidate_id()
    candidate_context = workflow.build_coordinator_candidate_context(candidate_id)

    distinct_sources = {ev.source.rsplit("/", 1)[-1].strip().lower() for ev in events if ev.source}
    primary_summary = (
        "\n\n".join(f"{ev.source.rsplit('/', 1)[-1]}: {ev.summary}" for ev in events)
        if len(distinct_sources) > 1
        else "\n\n".join(ev.summary for ev in events)
    )
    refresh_reason = coordinator.principles_refresh_reason(step.value)
    context = {
        "step": step.value,
        "workflow_name": workflow.workflow_name,
        "session_directory": workflow.session_directory,
        "shared_directory": workflow.shared_directory,
        "operator_intent_path": workflow.shared_directory / "operator_intent.md",
        "coordinator_register_path": _coordinator_register_path(workflow.session_directory),
        "open_watchpoints": tuple(workflow.coordinator_open_watchpoints),
        "recent_decisions": tuple(workflow.coordinator_decision_log[-6:]),
        "situation_snapshot": build_session_overview(workflow),
        "events": [ev.model_dump() for ev in events],
        "primary_summary": primary_summary,
        "candidate_id": candidate_id,
        "candidate_context": candidate_context,
        "compaction_reanchor_due": coordinator.compaction_reanchor_due,
        "principles_refresh_due": refresh_reason is not None,
        "principles_refresh_reason": refresh_reason or "",
        "principle_reanchor_paths": [
            str(path) for path in resolve_principle_paths(("oversight", "eval", "ui_copy"))
        ],
    }
    user_hdr = workflow.render_role_prompt(
        "common/user.j2",
        {
            "viewer_workgroup": coordinator.workgroup.workgroup_name,
            "viewer_member": coordinator.get_full_name(),
        },
    )
    step_body = workflow.render_role_prompt(template_name, context)
    submitted = await coordinator.request_submission(
        merge_prompts([user_hdr, step_body]),
        expected_tools,
        retry_prompt=retry_hint,
        max_attempts=3,
    )
    if not submitted:
        raise AgentStepSubmissionError(
            f"{coordinator.get_full_name()} did not call {sorted(expected_tools.tools)} in `{step.value}`.",
            agent=coordinator,
            step=expected_tools.step,
        )


async def _maybe_auto_rotate_idle_coordinator(
    workflow: TaskPoolWorkflow,
    coordinator: BaseCoordinatorAgent,
) -> None:
    """Losslessly rotate `Coordinator` at the post-2-compaction 55% watermark during 60s operator idle."""
    await poll_workflow_operator_chat_lifecycle(workflow)
    trigger = coordinator.evaluate_window_lifecycle_decision().reason
    if trigger is None:
        return

    is_busy, secs_since_input = await _query_coordinator_courtesy_state(coordinator)
    if is_busy or (secs_since_input is not None and secs_since_input < _AUTO_ROTATE_IDLE_SECONDS):
        return

    await coordinator.execute_operator_confirmed_rotation()
