# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Opt-in 5-state resident `Coordinator` event loop, cross-process event bus, and live register.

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
import sqlite3
import time
from collections.abc import Collection, Mapping, Sequence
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
from forersi.workflow_runtimes.evaluation.metrics import EXPLORATION_MAP_FILENAME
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
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    TARGET_PROFILE_FILENAME,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    compute_oversight_spend_breakdown,
    format_oversight_split_clause,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import build_session_overview
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls, StateGraph, StepSpec

if TYPE_CHECKING:
    from forersi.workflow_runtimes.coordinator_agent import BaseCoordinatorAgent
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

_COORDINATOR_EVENTS_FILENAME = "coordinator_events.jsonl"
_COORDINATOR_REGISTER_FILENAME = "coordinator_register.md"
_COURTESY_INPUT_QUIET_SECONDS = 25.0
_AUTO_ROTATE_IDLE_SECONDS = 60.0
_EVENT_POLL_INTERVAL_SECONDS = 2.0
_MAX_CLOSEOUT_TURN_RETRIES = 3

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

    event_id: str = Field(default_factory=lambda: uuid4().hex[:12], min_length=1)
    kind: CoordinatorEventKind
    source: str = "workflow"
    summary: str
    candidate_id: str | None = None
    coalesce_key: str = ""
    relay_to_team: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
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
                purpose="Parse initial `--task` into `TaskSubmission`, `operator_intent.md`, and role allocations.",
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


_COORDINATOR_STATE_GRAPH: StateGraph[CoordinatorStep] = build_coordinator_state_graph("coordinator")

_ARBITRATE_ESCALATION_TOOLS = _COORDINATOR_STATE_GRAPH.get(
    CoordinatorStep.ARBITRATE_ESCALATION
).expected_tool_calls()
_REVIEW_CHECKPOINT_TOOLS = _COORDINATOR_STATE_GRAPH.get(
    CoordinatorStep.REVIEW_CHECKPOINT
).expected_tool_calls()
_VERIFY_CLOSEOUT_TOOLS = _COORDINATOR_STATE_GRAPH.get(
    CoordinatorStep.VERIFY_CLOSEOUT
).expected_tool_calls()

__all__ = [
    "CoordinatorEvent",
    "CoordinatorEventKind",
    "CoordinatorStep",
    "ack_coordinator_events",
    "build_coordinator_state_graph",
    "clear_coordinator_events",
    "coordinator_events_path",
    "drain_coordinator_notices",
    "enqueue_coordinator_event",
    "peek_coordinator_events",
    "run_resident_coordinator_loop",
    "write_coordinator_register",
]


# ------------------------------------------------------------------
# Cross-process `coordinator_events.jsonl` queue & live register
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


def _read_pending_coordinator_events(session_directory: Path) -> list[CoordinatorEvent]:
    """Read pending `CoordinatorEvent` rows from `coordinator_events.jsonl` in FIFO order."""
    queue_file = coordinator_events_path(session_directory)
    if not queue_file.is_file():
        return []
    events: list[CoordinatorEvent] = []
    with suppress(OSError):
        raw_text = queue_file.read_text(encoding="utf-8")
        for line_no, raw_line in enumerate(raw_text.splitlines(), 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                event = CoordinatorEvent.model_validate_json(stripped)
                if "event_id" not in event.model_fields_set or not event.event_id.strip():
                    raise ValueError("Missing durable `event_id`")
                events.append(event)
            except ValueError as exc:
                logger.warning(
                    "Skipping malformed coordinator event at {}:{}: {}",
                    queue_file,
                    line_no,
                    exc,
                )
    return events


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
    queue_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    serialized = "".join(event.model_dump_json() + "\n" for event in events)
    write_private_text(queue_file, serialized)
    return queue_file


def _coordinator_events_lock_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/coordinator_events.lock`."""
    return coordinator_events_path(session_directory).with_suffix(".lock")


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
    )
    with exclusive_file_lock(_coordinator_events_lock_path(session_directory)):
        existing = _read_pending_coordinator_events(session_directory)
        if effective_key:
            existing = [
                ev for ev in existing if not (ev.kind == kind and ev.coalesce_key == effective_key)
            ]
        existing.append(new_event)
        return _write_coordinator_events_atomic(session_directory, existing)


def peek_coordinator_events(
    session_directory: Path,
    *,
    kind: CoordinatorEventKind | None = None,
    coalesce_all_of_kind: bool = True,
) -> list[CoordinatorEvent]:
    """Non-destructively read pending `CoordinatorEvent` rows (optionally filtered by `kind`)."""
    existing = _read_pending_coordinator_events(session_directory)
    if not existing or kind is None:
        return existing
    matched = [ev for ev in existing if ev.kind == kind]
    if not matched or coalesce_all_of_kind:
        return matched
    return matched[:1]


def ack_coordinator_events(
    session_directory: Path,
    event_ids: Collection[str],
) -> int:
    """Atomically remove acknowledged `event_ids` under `coordinator_events.lock`, unlinking when empty."""
    ack_set = {eid.strip() for eid in event_ids if eid and eid.strip()}
    if not ack_set or not coordinator_events_path(session_directory).is_file():
        return 0
    with exclusive_file_lock(_coordinator_events_lock_path(session_directory)):
        existing = _read_pending_coordinator_events(session_directory)
        if not existing:
            return 0
        remaining = [ev for ev in existing if ev.event_id not in ack_set]
        removed = len(existing) - len(remaining)
        if removed > 0:
            _write_coordinator_events_atomic(session_directory, remaining)
        return removed


def clear_coordinator_events(
    session_directory: Path,
    *,
    kind: CoordinatorEventKind | None = None,
) -> None:
    """Remove queued `CoordinatorEvent` rows (all or matching `kind`) under `coordinator_events.lock`."""
    queue_file = coordinator_events_path(session_directory)
    if kind is not None and not queue_file.is_file():
        return
    with exclusive_file_lock(_coordinator_events_lock_path(session_directory)):
        if kind is None:
            queue_file.unlink(missing_ok=True)
            return
        existing = _read_pending_coordinator_events(session_directory)
        if not existing:
            return
        remaining = [ev for ev in existing if ev.kind != kind]
        if len(remaining) != len(existing):
            _write_coordinator_events_atomic(session_directory, remaining)


async def drain_coordinator_notices(
    workflow: TaskPoolWorkflow,
    coordinator: BaseCoordinatorAgent,
) -> list[CoordinatorEvent]:
    """Peek, deliver, relay, checkpoint, and acknowledge pending `intent_notice` events."""
    if not coordinator_events_path(workflow.session_directory).is_file():
        return []
    pending = await asyncio.to_thread(
        peek_coordinator_events,
        workflow.session_directory,
        kind="intent_notice",
        coalesce_all_of_kind=True,
    )
    if not pending:
        return []
    settled_ids = workflow.settled_coordinator_event_ids()
    already_settled = [ev.event_id for ev in pending if ev.event_id in settled_ids]
    if already_settled:
        await asyncio.to_thread(
            ack_coordinator_events,
            workflow.session_directory,
            already_settled,
        )
    delivered: list[CoordinatorEvent] = []
    for ev in pending:
        if ev.event_id in settled_ids:
            continue
        if workflow.shutting_down or workflow.stop_requested.is_set():
            break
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
        delivered.append(ev)
    if delivered:
        delivered_ids = [ev.event_id for ev in delivered]
        workflow.record_settled_coordinator_events(delivered_ids)
        workflow.save_checkpoint()
        await asyncio.to_thread(
            ack_coordinator_events,
            workflow.session_directory,
            delivered_ids,
        )
    return delivered


async def _safe_write_coordinator_register(
    workflow: TaskPoolWorkflow,
    *,
    active_state: CoordinatorStep,
) -> None:
    """Best-effort refresh of `coordinator_register.md` without crashing the resident event loop."""
    try:
        await asyncio.to_thread(
            write_coordinator_register,
            workflow,
            active_state=active_state,
            open_watchpoints=tuple(workflow.coordinator_open_watchpoints),
        )
    except (OSError, sqlite3.Error, ValueError) as exc:
        logger.warning(
            "Could not refresh coordinator register for {}: {}",
            workflow.session_directory,
            exc,
        )


def write_coordinator_register(
    workflow: TaskPoolWorkflow,
    *,
    active_state: CoordinatorStep,
    open_watchpoints: Sequence[str] = (),
) -> Path:
    """Write a compact `<session>/runtime/workflow/coordinator_register.md` pointing to live stores."""
    session_dir = workflow.session_directory
    register_file = _coordinator_register_path(session_dir)
    register_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    explorations_dir = (session_dir / EXPLORATIONS_DIR_NAME).resolve()
    exploration_map_file = explorations_dir / EXPLORATION_MAP_FILENAME
    lineage_db_file = explorations_dir / EXPLORATION_DB_FILENAME

    items = (
        workflow.exploration_pool.list()
        if not workflow.exploration_pool.read_only or lineage_db_file.is_file()
        else []
    )
    eff_budget = resolve_effective_session_budget_and_usage(
        session_dir,
        own_usage=workflow.cached_usage_summary,
        active_seconds=workflow.task.elapsed_seconds,
    )
    spend_split = compute_oversight_spend_breakdown(session_dir, eff_budget.own_usage)
    intent_path = resolve_session_brief_path(session_dir, OPERATOR_INTENT_FILENAME)
    profile_path = resolve_session_brief_path(session_dir, TARGET_PROFILE_FILENAME)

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
        f"- Target profile: `{profile_path.name}`={'ready' if profile_path.is_file() else 'pending'}",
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
        f"- Exploration map (read firsthand for live DAG and slice attribution): `{exploration_map_file}` ({'present' if exploration_map_file.is_file() else 'pending'})",
        f"- Lineage store: `{lineage_db_file}` ({'present' if lineage_db_file.is_file() else 'pending'})",
    ]

    if open_watchpoints:
        lines.extend(["", "## Open Watchpoints & Acceptance Checks"])
        for wp in open_watchpoints:
            lines.append(f"- {wp}")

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
    last_input_ms = 0

    # Query latest operator input FIRST so Pi refreshes `/state` (updating `remote_idle`,
    # `remote_compacting`, and `last_editor_change_unix_ms`) before checking `is_operator_turn_busy()`.
    latest_input_fn = getattr(runtime, "latest_operator_input_unix_ms", None)
    if callable(latest_input_fn):
        try:
            pane_input_ms = await latest_input_fn()
            if (
                isinstance(pane_input_ms, int | float)
                and not isinstance(pane_input_ms, bool)
                and pane_input_ms > 0
            ):
                last_input_ms = max(last_input_ms, int(pane_input_ms))
        except Exception as exc:
            logger.debug(
                "Failed to query latest operator input timestamp for {}: {}",
                coordinator.get_full_name(),
                exc,
            )

    editor_ms = getattr(runtime, "last_editor_change_unix_ms", 0)
    if isinstance(editor_ms, int | float) and not isinstance(editor_ms, bool) and editor_ms > 0:
        last_input_ms = max(last_input_ms, int(editor_ms))

    now_ms = int(time.time() * 1000)

    turn_lock = getattr(coordinator, "foreground_turn_lock", None)
    busy = (
        bool(getattr(coordinator, "operator_rotation_in_flight", False))
        or bool(getattr(coordinator, "operator_rotation_requested", False))
        or bool(getattr(coordinator, "_entry_handoff_in_flight", False))
        or bool(turn_lock is not None and turn_lock.locked())
    )
    if not busy:
        busy_fn = getattr(runtime, "is_operator_turn_busy", None)
        if callable(busy_fn):
            try:
                busy = bool(busy_fn())
            except Exception as exc:
                logger.debug(
                    "Failed to query operator turn busy state for {}: {}",
                    coordinator.get_full_name(),
                    exc,
                )

    if last_input_ms <= 0 or last_input_ms > now_ms:
        return busy, None
    elapsed_sec = (now_ms - last_input_ms) / 1000.0
    return busy, elapsed_sec


def _is_coordinator_dispatch_blocked(coordinator: BaseCoordinatorAgent) -> bool:
    """Return whether rotation, entry handoff, or an active foreground turn blocks event dispatch."""
    turn_lock = getattr(coordinator, "foreground_turn_lock", None)
    return (
        bool(getattr(coordinator, "operator_rotation_in_flight", False))
        or bool(getattr(coordinator, "operator_rotation_requested", False))
        or bool(getattr(coordinator, "_entry_handoff_in_flight", False))
        or bool(turn_lock is not None and turn_lock.locked())
    )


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
    if workflow.shutting_down or workflow.stop_requested.is_set():
        return
    state = graph.validate_transition(
        state,
        CoordinatorStep.RESIDENT_WATCH,
        trigger="submit_task" if needs_parse else "preseeded_or_resumed_task",
    ).next_state
    await _safe_write_coordinator_register(workflow, active_state=state)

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

    async def _ack_settled_batch_ids(ids: Sequence[str]) -> bool:
        settled_now = workflow.settled_coordinator_event_ids()
        settled_in_batch = [eid for eid in ids if eid in settled_now]
        if settled_in_batch:
            await asyncio.to_thread(
                ack_coordinator_events,
                workflow.session_directory,
                settled_in_batch,
            )
        return len(settled_in_batch) == len(ids)

    closeout_failures = 0
    non_closeout_failures = 0
    idle_since_monotonic = time.monotonic()
    while (
        not workflow.shutting_down
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        # 0. Reconcile already-settled checkpoint receipts before inspecting or dispatching events.
        pending_events = await asyncio.to_thread(
            peek_coordinator_events,
            workflow.session_directory,
        )
        settled_ids = workflow.settled_coordinator_event_ids()
        if pending_events and settled_ids:
            already_settled = [ev.event_id for ev in pending_events if ev.event_id in settled_ids]
            if already_settled:
                await asyncio.to_thread(
                    ack_coordinator_events,
                    workflow.session_directory,
                    already_settled,
                )
                pending_events = [ev for ev in pending_events if ev.event_id not in settled_ids]

        # Reconcile stale closeout rows and re-hydrate crash/pause-interrupted closeout from checkpoint.
        closeout_due = workflow.has_pending_closeout_request()
        pending_closeout_cid = workflow.pending_closeout_candidate_id()
        stale_closeout_ids = [
            ev.event_id
            for ev in pending_events
            if ev.kind == "closeout_request"
            and (not closeout_due or ev.candidate_id != pending_closeout_cid)
        ]
        if stale_closeout_ids:
            await asyncio.to_thread(
                ack_coordinator_events,
                workflow.session_directory,
                stale_closeout_ids,
            )
            stale_set = set(stale_closeout_ids)
            pending_events = [ev for ev in pending_events if ev.event_id not in stale_set]
        if closeout_due and not any(ev.kind == "closeout_request" for ev in pending_events):
            await asyncio.to_thread(
                enqueue_coordinator_event,
                workflow.session_directory,
                kind="closeout_request",
                source="resume_recovery",
                candidate_id=pending_closeout_cid,
                coalesce_key="active_closeout",
                summary=workflow.describe_pending_closeout_request(),
            )
            pending_events = await asyncio.to_thread(
                peek_coordinator_events,
                workflow.session_directory,
            )

        # 1. Drain zero-token `intent_notice` events immediately without interrupting the operator.
        if any(ev.kind == "intent_notice" for ev in pending_events):
            await drain_coordinator_notices(workflow, coordinator)
            pending_events = await asyncio.to_thread(
                peek_coordinator_events,
                workflow.session_directory,
            )
            settled_ids = workflow.settled_coordinator_event_ids()
            if settled_ids:
                pending_events = [ev for ev in pending_events if ev.event_id not in settled_ids]

        next_kind: CoordinatorEventKind | None = None
        priority_kinds: tuple[CoordinatorEventKind, ...] = (
            "closeout_request",
            "escalation_request",
            "checkpoint_review",
        )
        for priority_kind in priority_kinds:
            if any(ev.kind == priority_kind for ev in pending_events):
                next_kind = priority_kind
                break

        if next_kind is not None:
            is_busy, secs_since_input = await _query_coordinator_courtesy_state(coordinator)
            if is_busy or (
                secs_since_input is not None and secs_since_input < _COURTESY_INPUT_QUIET_SECONDS
            ):
                await asyncio.sleep(1.0)
                continue

            coalesce_batch = next_kind in ("checkpoint_review", "closeout_request")
            batch = await asyncio.to_thread(
                peek_coordinator_events,
                workflow.session_directory,
                kind=next_kind,
                coalesce_all_of_kind=coalesce_batch,
            )
            settled_ids = workflow.settled_coordinator_event_ids()
            if settled_ids:
                batch = [ev for ev in batch if ev.event_id not in settled_ids]
            if not batch:
                continue

            batch_ids = tuple(ev.event_id for ev in batch)
            if next_kind == "closeout_request" and not workflow.has_pending_closeout_request():
                await asyncio.to_thread(
                    ack_coordinator_events,
                    workflow.session_directory,
                    batch_ids,
                )
                continue

            if _is_coordinator_dispatch_blocked(coordinator):
                await asyncio.sleep(1.0)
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
            await _safe_write_coordinator_register(workflow, active_state=state)

            should_exit_loop = False
            cancelled_during_turn = False
            try:
                await _dispatch_coordinator_event_turn(
                    workflow,
                    coordinator,
                    step=state,
                    events=batch,
                )
                await asyncio.to_thread(
                    ack_coordinator_events,
                    workflow.session_directory,
                    batch_ids,
                )
                if target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                    closeout_failures = 0
                else:
                    non_closeout_failures = 0
            except asyncio.CancelledError:
                cancelled_during_turn = True
                settled_now = workflow.settled_coordinator_event_ids()
                settled_in_batch = [eid for eid in batch_ids if eid in settled_now]
                if settled_in_batch:
                    with suppress(OSError):
                        ack_coordinator_events(workflow.session_directory, settled_in_batch)
                raise
            except AgentKickedTurnError:
                if await _ack_settled_batch_ids(batch_ids):
                    if target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                        closeout_failures = 0
                    else:
                        non_closeout_failures = 0
            except AgentQuotaExhaustedError as quota_err:
                if await _ack_settled_batch_ids(batch_ids):
                    logger.warning(
                        "Resident Coordinator `{}` raised quota error after checkpointing settlement; acknowledged without replay: {}",
                        target_state.value,
                        quota_err,
                    )
                    if target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                        closeout_failures = 0
                    else:
                        non_closeout_failures = 0
                elif await coordinator.try_recover_coordinator_quota(quota_err):
                    pass
                elif target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                    logger.warning(
                        "Resident Coordinator quota exhausted during `{}`; pausing session cleanly for resume: {}",
                        target_state.value,
                        quota_err,
                    )
                    workflow.request_operator_stop(
                        f"Resident Coordinator quota exhausted during closeout verification: {quota_err}",
                        finish_task=False,
                    )
                    should_exit_loop = True
                else:
                    await asyncio.to_thread(
                        ack_coordinator_events,
                        workflow.session_directory,
                        batch_ids,
                    )
                    logger.warning(
                        "Resident Coordinator quota exhausted during non-blocking `{}`; returning to RESIDENT_WATCH: {}",
                        target_state.value,
                        quota_err,
                    )
            except TURN_RUNTIME_EXCEPTIONS as turn_err:
                if await _ack_settled_batch_ids(batch_ids):
                    logger.warning(
                        "Resident Coordinator `{}` faulted after checkpointing settlement; acknowledged without replay: {}",
                        target_state.value,
                        turn_err,
                    )
                    if target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                        closeout_failures = 0
                    else:
                        non_closeout_failures = 0
                elif target_state == CoordinatorStep.VERIFY_CLOSEOUT:
                    closeout_failures += 1
                    if closeout_failures >= _MAX_CLOSEOUT_TURN_RETRIES:
                        logger.error(
                            "Resident Coordinator failed `{}` after {} attempts; pausing session cleanly: {}",
                            target_state.value,
                            closeout_failures,
                            turn_err,
                        )
                        workflow.request_operator_stop(
                            f"Resident Coordinator failed closeout verification after {closeout_failures} attempts: {turn_err}",
                            finish_task=False,
                        )
                        should_exit_loop = True
                    else:
                        logger.warning(
                            "Resident Coordinator `{}` fault ({}/{}); retrying after backoff: {}",
                            target_state.value,
                            closeout_failures,
                            _MAX_CLOSEOUT_TURN_RETRIES,
                            turn_err,
                        )
                        await asyncio.sleep(min(30.0, 5.0 * closeout_failures))
                else:
                    non_closeout_failures += 1
                    if workflow.shutting_down or workflow.stop_requested.is_set():
                        pass
                    elif non_closeout_failures < _MAX_CLOSEOUT_TURN_RETRIES:
                        logger.warning(
                            "Resident Coordinator background turn `{}` fault ({}/{}); keeping queued for retry: {}",
                            target_state.value,
                            non_closeout_failures,
                            _MAX_CLOSEOUT_TURN_RETRIES,
                            turn_err,
                        )
                        await asyncio.sleep(min(30.0, 5.0 * non_closeout_failures))
                    else:
                        await asyncio.to_thread(
                            ack_coordinator_events,
                            workflow.session_directory,
                            batch_ids,
                        )
                        logger.warning(
                            "Resident Coordinator background turn `{}` failed after {} attempts; returning to RESIDENT_WATCH: {}",
                            target_state.value,
                            non_closeout_failures,
                            turn_err,
                        )
                        non_closeout_failures = 0
            finally:
                idle_since_monotonic = time.monotonic()
                state = graph.validate_transition(
                    state,
                    CoordinatorStep.RESIDENT_WATCH,
                    trigger="turn_settled",
                ).next_state
                if not cancelled_during_turn:
                    await _safe_write_coordinator_register(workflow, active_state=state)
            if should_exit_loop:
                return
            continue

        # 2. Idle overnight lossless auto-rotation at post-compaction high-water mark (60s quiet).
        await _maybe_auto_rotate_idle_coordinator(
            workflow,
            coordinator,
            idle_since_monotonic=idle_since_monotonic,
        )

        # 3. Zero-token sleep until in-process wake, stop signal, or cross-process file poll.
        workflow.coordinator_wake_event.clear()
        if await asyncio.to_thread(peek_coordinator_events, workflow.session_directory):
            continue
        wake_task = asyncio.create_task(workflow.coordinator_wake_event.wait())
        stop_task = asyncio.create_task(workflow.stop_requested.wait())
        task_stop_task = asyncio.create_task(workflow.task.wait_for_stop())
        _, pending = await asyncio.wait(
            {wake_task, stop_task, task_stop_task},
            timeout=_EVENT_POLL_INTERVAL_SECONDS,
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
    context = {
        "step": step.value,
        "workflow_name": workflow.workflow_name,
        "session_directory": workflow.session_directory,
        "operator_intent_path": resolve_session_brief_path(
            workflow.session_directory, OPERATOR_INTENT_FILENAME
        ),
        "coordinator_register_path": _coordinator_register_path(workflow.session_directory),
        "open_watchpoints": tuple(workflow.coordinator_open_watchpoints),
        "recent_decisions": tuple(workflow.coordinator_decision_log[-6:]),
        "situation_snapshot": build_session_overview(workflow),
        "events": [ev.model_dump() for ev in events],
        "primary_summary": primary_summary,
        "candidate_id": candidate_id,
        "candidate_context": candidate_context,
    }
    user_hdr = workflow.render_role_prompt(
        "common/user.j2",
        {
            "viewer_workgroup": coordinator.workgroup.workgroup_name,
            "viewer_member": coordinator.get_full_name(),
        },
    )
    step_body = workflow.render_role_prompt(template_name, context)
    prev_event_ids = coordinator.active_coordinator_event_ids
    prev_closeout_cid = coordinator.active_closeout_candidate_id
    prev_closeout_intent_rev = getattr(coordinator, "active_closeout_intent_revision", None)
    coordinator.active_coordinator_event_ids = tuple(ev.event_id for ev in events)
    if step == CoordinatorStep.VERIFY_CLOSEOUT:
        from forersi.workflow_runtimes.coordinator_agent import read_operator_intent_revision

        coordinator.active_closeout_candidate_id = candidate_id
        coordinator.active_closeout_intent_revision = await asyncio.to_thread(
            read_operator_intent_revision,
            workflow.session_directory,
        )
    try:
        submitted = await coordinator.request_submission(
            merge_prompts([user_hdr, step_body]),
            expected_tools,
            retry_prompt=retry_hint,
            max_attempts=3,
        )
    finally:
        coordinator.active_coordinator_event_ids = prev_event_ids
        if step == CoordinatorStep.VERIFY_CLOSEOUT:
            coordinator.active_closeout_candidate_id = prev_closeout_cid
            coordinator.active_closeout_intent_revision = prev_closeout_intent_rev
    if not submitted:
        raise AgentStepSubmissionError(
            f"{coordinator.get_full_name()} did not call {sorted(expected_tools.tools)} in `{step.value}`.",
            agent=coordinator,
            step=expected_tools.step,
        )


async def _maybe_auto_rotate_idle_coordinator(
    workflow: TaskPoolWorkflow,
    coordinator: BaseCoordinatorAgent,
    *,
    idle_since_monotonic: float = 0.0,
) -> None:
    """Losslessly rotate `Coordinator` at the post-2-compaction 55% watermark during 60s operator idle."""
    if _is_coordinator_dispatch_blocked(coordinator) or coordinator.agent_runtime.turn_active:
        return
    recent_activity_at = max(
        float(idle_since_monotonic),
        float(getattr(coordinator.agent_runtime, "last_stream_activity_at", 0.0) or 0.0),
    )
    if (
        recent_activity_at > 0.0
        and (time.monotonic() - recent_activity_at) < _AUTO_ROTATE_IDLE_SECONDS
    ):
        return
    trigger = coordinator.evaluate_window_lifecycle_decision().reason
    if trigger is None:
        return

    is_busy, secs_since_input = await _query_coordinator_courtesy_state(coordinator)
    if is_busy or (secs_since_input is not None and secs_since_input < _AUTO_ROTATE_IDLE_SECONDS):
        return

    try:
        await coordinator.execute_operator_confirmed_rotation()
    except TURN_RUNTIME_EXCEPTIONS as exc:
        logger.warning(
            "Resident Coordinator idle auto-rotation failed for {}: {}",
            coordinator.get_full_name(),
            exc,
        )
