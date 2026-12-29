# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner primary-execution outcome latching and cancellation-safe teardown engine.

Owns the boundary between primary workflow execution and multi-second resource teardown across
`BaseWorkflow`, `TaskPoolWorkflow`, `LeadCheckerPoolWorkflow`, and `WorkflowRunner`:

    primary execution exits (before first teardown await)
        +-- host/run-task not stopping --> latch immutable `_PrimarySettlement` once
        |     ("completed" | "paused" + stop_reason/report_outcome | "failed" + exception)
        |     & set `shutting_down = True` (closing late `.stop-request` mutation channels)
        +-- active mid-run host stop   --> leave settlement unlatched & mark `host_cancelled`
        v
    `run_teardown_sequence` / `drain_tasks_uncancelled`
        --> drain all companion sidecars, leases, hooks, checkpoints, members, and `report.md`
            even when secondary cancellations (`SIGTERM`, `.stop-<pid>`, `herdr.sock` unlink) land
        --> align Python 3.13 `cancelling()` / `uncancel()` and enforce latched outcome on disk
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from subprocess import CalledProcessError
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger

from forersi.workflow_runtimes.handoffs.quota_recovery import is_controlled_operator_stop_reason
from forersi.workflow_runtimes.handoffs.turn_errors import extract_turn_faults
from forersi.workflow_runtimes.monitoring.member_snapshot import read_preserved_pause_member_states
from forersi.workflow_runtimes.types import WorkflowState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "RunSettlement",
    "drain_tasks_uncancelled",
    "execute_workflow_run",
    "run_teardown_sequence",
]


@dataclass(frozen=True, slots=True)
class _PrimarySettlement:
    """Immutable terminal primary-execution disposition latched before teardown begins."""

    kind: Literal["completed", "paused", "failed"]
    state: WorkflowState
    stop_reason: str | None = None
    report_outcome: str | None = None
    exception: BaseException | None = None


class RunSettlement:
    """Single owner of one `BaseWorkflow.run()` invocation's terminal disposition."""

    def __init__(self) -> None:
        self.settlement: _PrimarySettlement | None = None

    @property
    def is_latched(self) -> bool:
        """Return `True` once primary execution has locked its terminal disposition."""
        return self.settlement is not None

    @property
    def kind(self) -> Literal["completed", "paused", "failed"] | None:
        """Return the latched settlement kind, or `None` when unsettled."""
        return self.settlement.kind if self.settlement is not None else None

    @property
    def is_completed(self) -> bool:
        """Return `True` when primary execution settled as natural `COMPLETED`."""
        return self.settlement is not None and self.settlement.kind == "completed"

    def begin_run(self, workflow: BaseWorkflow) -> tuple[asyncio.Task[Any] | None, int]:
        """Reset run-scoped settlement state and return `(current_task, entry_cancelling)`."""
        self.settlement = None
        task = asyncio.current_task()
        entry_cancelling = task.cancelling() if task is not None else 0
        workflow.pausing_on_shutdown = False
        workflow.usage_ledger.reset_shutdown_state()
        return task, entry_cancelling

    def is_pausing(
        self,
        workflow: BaseWorkflow,
        *,
        raw_outcome: WorkflowState | None = None,
    ) -> bool:
        """Return whether teardown should preserve paused member transcripts rather than retiring seats."""
        if self.settlement is not None:
            return self.settlement.kind != "completed"
        return bool(
            workflow.host_cancelled
            or workflow.is_operator_host_stopping()
            or raw_outcome == WorkflowState.STOPPED
            or workflow.stop_reason
        )

    def latch_exception(
        self,
        workflow: BaseWorkflow,
        exc: BaseException,
    ) -> _PrimarySettlement | None:
        """Idempotently classify and latch `exc` before async teardown if primary work was not host-stopped."""
        workflow.shutting_down = True
        if self.settlement is not None:
            return self.settlement
        if workflow.standby or workflow.storage_abandoned:
            return None
        if isinstance(exc, asyncio.CancelledError) or workflow.is_operator_host_stopping():
            if workflow.is_operator_host_stopping() and not workflow.host_cancelled:
                workflow.mark_host_cancelled()
            return None

        turn_faults = extract_turn_faults(exc)
        formatted = _format_unhandled_workflow_failure(workflow, exc)
        if turn_faults:
            reason = formatted or str(turn_faults[0])
            workflow.stop_reason = reason
            logger.error("Workflow paused on runtime/quota fault: {}", reason)
            workflow.on_turn_fault_pause(reason)
            self.settlement = _PrimarySettlement(
                kind="paused",
                state=WorkflowState.STOPPED,
                stop_reason=reason,
                report_outcome=workflow.report_outcome or reason,
            )
            workflow.pausing_on_shutdown = True
            return self.settlement

        reason = formatted or type(exc).__name__
        workflow.stop_reason = reason
        self.settlement = _PrimarySettlement(
            kind="failed",
            state=WorkflowState.FAILED,
            stop_reason=reason,
            report_outcome=workflow.report_outcome,
            exception=exc,
        )
        workflow.pausing_on_shutdown = True
        return self.settlement

    def latch_outcome(
        self,
        workflow: BaseWorkflow,
        *,
        completed: bool,
        report_outcome: str | None = None,
    ) -> _PrimarySettlement | None:
        """Idempotently latch a non-exception primary exit (`completed` or resumable/terminal `paused`)."""
        workflow.shutting_down = True
        if self.settlement is not None:
            return self.settlement
        if workflow.standby or workflow.storage_abandoned:
            return None
        if workflow.is_operator_host_stopping():
            if not workflow.host_cancelled:
                workflow.mark_host_cancelled()
            return None

        if report_outcome is not None:
            workflow.report_outcome = report_outcome
        if completed:
            workflow.stop_reason = None
            self.settlement = _PrimarySettlement(
                kind="completed",
                state=WorkflowState.COMPLETED,
                stop_reason=None,
                report_outcome=workflow.report_outcome,
            )
            return self.settlement

        self.settlement = _PrimarySettlement(
            kind="paused",
            state=WorkflowState.STOPPED,
            stop_reason=workflow.stop_reason,
            report_outcome=workflow.report_outcome,
        )
        workflow.pausing_on_shutdown = True
        return self.settlement

    def apply_before_persistence(
        self,
        workflow: BaseWorkflow,
        *,
        fallback_outcome: WorkflowState | None = None,
        stop_marker_exists: bool = False,
    ) -> WorkflowState:
        """Restore latched primary diagnostics or scrub collateral host-stop noise before flushing disk."""
        if (
            workflow.is_operator_host_stopping() or stop_marker_exists
        ) and not workflow.host_cancelled:
            workflow.mark_host_cancelled()
        if workflow.standby and workflow.prior_state is not None:
            return workflow.prior_state
        if self.settlement is not None:
            workflow.stop_reason = self.settlement.stop_reason
            if self.settlement.report_outcome is not None:
                workflow.report_outcome = self.settlement.report_outcome
            return self.settlement.state
        if workflow.host_cancelled or workflow.is_operator_host_stopping() or stop_marker_exists:
            _clear_collateral_host_stop_state(workflow)
            return WorkflowState.STOPPED
        return fallback_outcome or WorkflowState.COMPLETED

    def resolve_exception_state(
        self,
        workflow: BaseWorkflow,
        error: BaseException,
        *,
        stop_marker_exists: bool = False,
    ) -> tuple[WorkflowState, bool]:
        """Resolve `(persisted_state, swallow_as_clean_host_stop)` when `runner.run` catches `error`."""
        current_task = asyncio.current_task()
        caller_cancelling = current_task is not None and current_task.cancelling() > 0
        host_stopping = (
            workflow.is_operator_host_stopping()
            or stop_marker_exists
            or isinstance(error, asyncio.CancelledError)
        )
        if (
            host_stopping
            and self.kind != "failed"
            and not workflow.storage_abandoned
            and not workflow.host_cancelled
        ):
            workflow.mark_host_cancelled()

        if workflow.standby and workflow.prior_state is not None:
            swallow = (
                host_stopping
                and not isinstance(error, asyncio.CancelledError)
                and not caller_cancelling
            )
            return workflow.prior_state, swallow

        if self.settlement is not None:
            workflow.stop_reason = self.settlement.stop_reason
            if self.settlement.report_outcome is not None:
                workflow.report_outcome = self.settlement.report_outcome
            if self.settlement.kind == "failed":
                return WorkflowState.FAILED, False
            swallow = (
                host_stopping
                and not isinstance(error, asyncio.CancelledError)
                and not caller_cancelling
            )
            return self.settlement.state, swallow

        if host_stopping or workflow.host_cancelled:
            _clear_collateral_host_stop_state(workflow)
            swallow = not isinstance(error, asyncio.CancelledError) and not caller_cancelling
            return WorkflowState.STOPPED, swallow

        if not workflow.stop_reason:
            workflow.stop_reason = _format_unhandled_workflow_failure(workflow, error)
        return WorkflowState.FAILED, False


async def drain_tasks_uncancelled(
    tasks: Iterable[asyncio.Task[Any] | None],
    *,
    cancel: bool = False,
) -> bool:
    """Await all `tasks` to completion via `asyncio.wait` and retrieve exceptions without leaking."""
    concrete = tuple(task for task in tasks if task is not None)
    pending = tuple(task for task in concrete if not task.done())
    if cancel:
        for task in pending:
            task.cancel()
    caught_cancel = False
    while pending:
        try:
            await asyncio.wait(pending)
        except asyncio.CancelledError:
            caught_cancel = True
            if cancel:
                for task in pending:
                    if not task.done():
                        task.cancel()
        pending = tuple(task for task in pending if not task.done())
    for task in concrete:
        if task.done() and not task.cancelled():
            _ = task.exception()
    return caught_cancel


async def run_teardown_sequence(
    *steps: Callable[[], Awaitable[object]],
) -> None:
    """Execute ordered async teardown steps to 100% completion before propagating caller cancellation."""
    current = asyncio.current_task()
    initial_cancelling = current.cancelling() if current is not None else 0
    caught_cancel = False
    first_error: BaseException | None = None
    for step in steps:

        async def _run_step(target: Callable[[], Awaitable[object]] = step) -> object:
            return await target()

        step_task = asyncio.create_task(_run_step())
        while not step_task.done():
            try:
                await asyncio.wait((step_task,))
            except asyncio.CancelledError:
                if current is not None and current.cancelling() > initial_cancelling:
                    caught_cancel = True
        if step_task.cancelled():
            if current is not None and current.cancelling() > initial_cancelling:
                caught_cancel = True
            continue
        exc = step_task.exception()
        if exc is not None:
            if isinstance(exc, asyncio.CancelledError):
                if current is not None and current.cancelling() > initial_cancelling:
                    caught_cancel = True
            elif first_error is None:
                first_error = exc
        elif step_task.result() is True and (
            current is not None and current.cancelling() > initial_cancelling
        ):
            caught_cancel = True
    if first_error is not None:
        raise first_error
    if caught_cancel or (current is not None and current.cancelling() > initial_cancelling):
        raise asyncio.CancelledError()


async def execute_workflow_run(workflow: BaseWorkflow, workspace_id: str) -> WorkflowState:
    """Execute `workflow.run_workflow`, drain `subflow_tasks`, close members, and settle outcome."""
    from forersi.workflow_runtimes.runtime.operator_lifecycle import (
        refresh_workflow_member_tool_calls,
    )
    from forersi.workflow_runtimes.runtime.persistence import mark_workflow_stopping_mode

    settlement_ctl = workflow.run_settlement
    current_task, entry_cancelling = settlement_ctl.begin_run(workflow)
    raw_outcome: WorkflowState | None = None
    caught_unlatched_cancel = False
    workflow.active_workspace_id = workspace_id
    if not workflow.standby:
        try:
            workflow.cache_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning(
                "Could not prepare shared cache directory {}: {}",
                workflow.cache_directory,
                exc,
            )
    if not workflow.standby and not workflow.storage_abandoned:
        await workflow.usage_ledger.ensure_node_usage_loaded_async()
    if workflow.resume or workflow.standby:
        try:
            await refresh_workflow_member_tool_calls(workflow, include_saved=True)
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            logger.warning("Skipping initial member tool-call refresh: {}", exc)

    try:
        async with workflow.subflow_tasks:
            try:
                workflow.async_persistence_enabled = not workflow.standby
                raw_outcome = await workflow.run_workflow(workspace_id)
            except BaseException as exc:
                settlement_ctl.latch_exception(workflow, exc)
                if not settlement_ctl.is_latched and isinstance(exc, asyncio.CancelledError):
                    caught_unlatched_cancel = True
                    if raw_outcome is None and not workflow.standby:
                        raw_outcome = WorkflowState.STOPPED
                if (
                    not settlement_ctl.is_latched
                    and workflow.is_operator_host_stopping()
                    and not isinstance(exc, asyncio.CancelledError)
                ):
                    raise asyncio.CancelledError() from None
                raise
            else:
                if not settlement_ctl.is_latched:
                    is_paused = raw_outcome == WorkflowState.STOPPED or bool(workflow.stop_reason)
                    settlement_ctl.latch_outcome(workflow, completed=not is_paused)
            finally:
                workflow.shutting_down = True
                workflow.async_persistence_enabled = False
                workflow.pausing_on_shutdown = settlement_ctl.is_pausing(
                    workflow,
                    raw_outcome=raw_outcome,
                )
                if workflow.pausing_on_shutdown:
                    mark_workflow_stopping_mode(workflow, "pause")
                    workflow.publish_agent_states(paused_all=True)
                await run_teardown_sequence(
                    workflow.drain_background_persistence,
                    workflow.close_workflow,
                )
    except BaseException as exc:
        settlement_ctl.latch_exception(workflow, exc)
        if not settlement_ctl.is_latched and isinstance(exc, asyncio.CancelledError):
            caught_unlatched_cancel = True
            if raw_outcome is None and not workflow.standby:
                raw_outcome = WorkflowState.STOPPED
    finally:
        workflow.shutting_down = True
        workflow.async_persistence_enabled = False

        async def _complete_run_teardown() -> None:
            await workflow.drain_background_persistence()
            settled_state = settlement_ctl.apply_before_persistence(
                workflow,
                fallback_outcome=raw_outcome,
            )
            await workflow.usage_ledger.drain_pending_usage_writes()
            final_paused = settlement_ctl.is_pausing(workflow, raw_outcome=settled_state)
            workflow.pausing_on_shutdown = final_paused
            if final_paused:
                mark_workflow_stopping_mode(workflow, "pause")
                workflow.publish_agent_states(paused_all=True)
            closing_member_pairs = tuple(
                dict.fromkeys(
                    (group.workgroup_name, agent.agent_name)
                    for group in tuple(workflow.workgroups.values())
                    for agent in tuple(group.agents.values())
                )
            )
            if workflow.workgroups:
                results = await asyncio.gather(
                    *(
                        workgroup.close_members(retire=not final_paused)
                        for workgroup in tuple(workflow.workgroups.values())
                    ),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException) and not isinstance(
                        result, asyncio.CancelledError
                    ):
                        logger.warning(
                            "Workgroup member cleanup failed during shutdown: {}", result
                        )
            workflow.usage_ledger.begin_post_close_shutdown()
            settled_state = settlement_ctl.apply_before_persistence(
                workflow,
                fallback_outcome=raw_outcome,
            )
            final_paused = settlement_ctl.is_pausing(workflow, raw_outcome=settled_state)
            workflow.pausing_on_shutdown = final_paused
            if not final_paused and not workflow.standby and not workflow.storage_abandoned:
                workflow.publish_agent_states(completed_all=True)
            if not workflow.standby and not workflow.storage_abandoned:
                await workflow.usage_ledger.drain_and_snapshot_portable_storage()
                try:
                    await refresh_workflow_member_tool_calls(
                        workflow,
                        include_saved=not workflow.saved_tool_calls_warmed,
                        force_pairs=closing_member_pairs,
                    )
                    workflow.publish_agent_states(
                        paused_all=final_paused,
                        completed_all=not final_paused,
                    )
                except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
                    logger.warning("Final member state publication failed during shutdown: {}", exc)
                await _mount_post_run_transcript_panes(workflow, workspace_id, paused=final_paused)
            settlement_ctl.apply_before_persistence(workflow, fallback_outcome=raw_outcome)
            if workflow.enclosing_parent_workflow is None:
                from forersi.agent_runtimes.account_profiles import (
                    clear_session_host_occupancy,
                )

                with suppress(OSError, ValueError, RuntimeError):
                    await asyncio.to_thread(
                        clear_session_host_occupancy,
                        workflow.session_directory,
                    )
            await workflow.after_run_teardown()

        teardown_task = asyncio.create_task(_complete_run_teardown())
        await drain_tasks_uncancelled((teardown_task,), cancel=False)
        if teardown_task.done() and not teardown_task.cancelled():
            teardown_exc = teardown_task.exception()
            if teardown_exc is not None and not isinstance(teardown_exc, asyncio.CancelledError):
                logger.opt(exception=teardown_exc).warning(
                    "Unexpected error during workflow run teardown for {!r}: {}",
                    workflow.terminal_session_name,
                    teardown_exc,
                )

    settled = settlement_ctl.settlement
    if settled is not None:
        while current_task is not None and current_task.cancelling() > entry_cancelling:
            current_task.uncancel()
        if settled.kind == "failed" and settled.exception is not None:
            raise settled.exception
        return settled.state

    if current_task is not None and current_task.cancelling() > entry_cancelling:
        raise asyncio.CancelledError()
    if workflow.standby and workflow.prior_state is not None:
        return workflow.prior_state
    fallback_outcome = (
        WorkflowState.STOPPED if caught_unlatched_cancel and raw_outcome is None else raw_outcome
    )
    return settlement_ctl.apply_before_persistence(workflow, fallback_outcome=fallback_outcome)


def _format_unhandled_workflow_failure(workflow: BaseWorkflow, error: BaseException) -> str:
    """Flatten `BaseExceptionGroup` leaves preserving multi-branch details and member tool errors."""
    leaves: list[BaseException] = []

    def _collect_leaves(exc: BaseException) -> None:
        if isinstance(exc, BaseExceptionGroup) and exc.exceptions:
            for sub in exc.exceptions:
                _collect_leaves(sub)
        else:
            leaves.append(exc)

    _collect_leaves(error)
    non_cancelled = [exc for exc in leaves if not isinstance(exc, asyncio.CancelledError)]
    active_leaves = non_cancelled or leaves or [error]

    formatted_leaves: list[str] = []
    for leaf in active_leaves:
        raw_msg = str(leaf).strip()
        type_name = type(leaf).__name__
        if not raw_msg:
            desc = type_name
        elif type(leaf) not in (RuntimeError, ValueError) and not raw_msg.startswith(type_name):
            desc = f"{type_name}: {raw_msg}"
        else:
            desc = raw_msg
        if desc not in formatted_leaves:
            formatted_leaves.append(desc)

    if len(formatted_leaves) == 1:
        body = formatted_leaves[0]
    else:
        total = len(formatted_leaves)
        lines = [formatted_leaves[0]]
        for idx, extra in enumerate(formatted_leaves[1:], start=2):
            lines.append(f"[{idx}/{total}] {extra}")
        body = "\n".join(lines)

    tool_errors: list[str] = []
    for group in tuple(workflow.workgroups.values()):
        for agent in tuple(group.agents.values()):
            if err_txt := (agent.last_unexpected_tool_error or "").strip():
                tagged = f"{group.workgroup_name}/{agent.agent_name}: {err_txt}"
                if err_txt not in body and tagged not in tool_errors:
                    tool_errors.append(tagged)
    if tool_errors:
        extra_block = "\n".join(f"Tool error ({item})" for item in tool_errors)
        return f"{body}\n{extra_block}"
    return body


def _clear_collateral_host_stop_state(workflow: BaseWorkflow) -> None:
    """Scrub non-operator collateral teardown errors from `stop_reason` and `report_outcome`."""
    if workflow.standby or workflow.run_settlement.is_latched:
        return
    task_store = getattr(workflow, "task", None)
    if task_store is not None and getattr(task_store, "recorded_stop", None) is not None:
        return
    if workflow.stop_reason and not is_controlled_operator_stop_reason(workflow.stop_reason):
        workflow.stop_reason = None
    raw_outcome = workflow.report_outcome
    if (
        raw_outcome
        and not is_controlled_operator_stop_reason(raw_outcome)
        and not raw_outcome.strip().lower().startswith("workflow paused before completion")
    ):
        workflow.report_outcome = None


async def _mount_post_run_transcript_panes(
    workflow: BaseWorkflow,
    workspace_id: str,
    *,
    paused: bool,
) -> None:
    """Keep agent entries visible in the left sidebar as read-only transcripts after live panes close."""
    if (
        not workspace_id
        or workflow.is_operator_host_stopping()
        or (
            workflow.enclosing_parent_workflow is not None
            and workflow.enclosing_parent_workflow.shutting_down
        )
        or (
            workflow.expected_terminal_socket is not None
            and not workflow.expected_terminal_socket.exists()
        )
    ):
        return
    session_name = workflow.terminal_session_name
    try:
        from forersi.agent_runtimes.usage.saved_transcript import (
            discover_saved_members,
            mount_saved_member_panes,
        )
        from forersi.utils.terminal import run_terminal
        from forersi.workflow_runtimes.runtime.quota_lifecycle import (
            resolve_saved_standby_role_configs,
        )

        info_res = await run_terminal(
            ["session", "info", "--json"],
            session_name,
            capture_output=True,
        )
        info = json.loads(info_res.stdout)
        if not info.get("running"):
            return
        ws_res = await run_terminal(["workspace", "list"], session_name, capture_output=True)
        workspaces = json.loads(ws_res.stdout).get("result", {}).get("workspaces", ())
        if not any(ws.get("workspace_id") == workspace_id for ws in workspaces):
            return
        explicit_paused = workflow.paused_checkpoint_members() if paused else set()
        paused_set = (
            (
                explicit_paused
                or await asyncio.to_thread(discover_saved_members, workflow.session_directory)
            )
            if paused
            else set()
        )
        preserved_states = read_preserved_pause_member_states(
            workflow.runtime_directory,
            active_paused_members=explicit_paused,
        )
        if not paused:
            preserved_states = {pair: st for pair, st in preserved_states.items() if st == "failed"}
        known_tool_calls = {
            (wg_part, ag_part): steps
            for full_key, steps in workflow.member_tool_call_counts.items()
            for wg_part, sep, ag_part in (full_key.partition("/"),)
            if sep and wg_part and ag_part
        }
        await mount_saved_member_panes(
            session_name,
            workflow.session_directory,
            workspace_id,
            paused_members=paused_set,
            member_states=preserved_states or None,
            member_tool_calls=known_tool_calls or None,
            role_configs=resolve_saved_standby_role_configs(workflow),
            inner_session_name=workflow.subworkflow_pane_prefix,
        )
    except (OSError, ValueError, RuntimeError, CalledProcessError) as exc:
        logger.warning("Skipping post-run transcript pane mount for {}: {}", session_name, exc)
