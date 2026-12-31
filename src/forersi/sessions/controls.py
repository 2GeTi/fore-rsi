# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-writer session control mutations delegated by UI surfaces and CLI helpers.

Centralizes operator pause threshold persistence, root/child resume and stop requests,
Coordinator conversation rotation requests, quota auto-resume toggles, and live budget/task
revision writes so read-only viewers (`ui/tui/`, `ui/web/`) never mutate session stores directly.
"""

from __future__ import annotations

import asyncio
import math
import os
from contextlib import suppress
from pathlib import Path

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    normalize_harness_usage_map,
)
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.coordinator_agent import record_operator_intent
from forersi.workflow_runtimes.coordinator_loop import enqueue_coordinator_event
from forersi.workflow_runtimes.exploration_pool.task import (
    HarnessBudget,
    Task,
    TaskRevision,
    TaskSubmission,
)
from forersi.workflow_runtimes.exploration_pool.task_state import read_task_stop
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    set_quota_auto_resume_enabled,
    spawn_detached_host_guardian,
    spawn_detached_quota_resume_watcher,
    spawn_detached_session_resume,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.monitoring import budget_pacing as _bp
from forersi.workflow_runtimes.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "extend_paused_session_budget",
    "persist_session_budget_revision",
    "resume_child_session",
    "resume_root_session",
    "set_session_quota_auto_resume",
    "sync_task_store_usage",
    "terminate_root_session",
    "write_coordinator_rotate_request",
    "write_operator_pause_state",
]


def _parse_positive_usd(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    value = float(raw)
    return round(value, 6) if math.isfinite(value) and value > 0.0 else None


def write_operator_pause_state(
    session_directory: Path,
    *,
    pause_at_cost_usd: float | None,
) -> _bp.OperatorPauseState | None:
    """Persist or clear the operator-only `--pause-after-cost` threshold under `<user_state_dir>`."""
    target = _parse_positive_usd(pause_at_cost_usd)
    if target is None:
        with suppress(OSError):
            _bp.operator_pause_state_path(session_directory).unlink(missing_ok=True)
        return None
    existing = _bp.read_operator_pause_state(session_directory)
    if (
        existing is not None
        and existing.active_target_cost_usd is not None
        and math.isclose(existing.active_target_cost_usd, target, rel_tol=1e-6, abs_tol=1e-4)
    ):
        return existing
    resolved = session_directory.resolve()
    spent = (
        _bp.resolve_effective_session_budget_and_usage(resolved).combined_usage.total.cost_usd
        if resolved.is_dir()
        else 0.0
    )
    if target > spent:
        return _bp.arm_operator_pause_after_cost(
            session_directory,
            target - spent,
            current_cost_usd=spent,
        )
    return _bp.arm_operator_pause_after_cost(
        session_directory,
        target,
        current_cost_usd=0.0,
    )


async def resume_child_session(
    target_directory: Path,
    *,
    wake_running_host: bool = False,
) -> bool:
    """Resume an independently actionable inner session via `.resume-request` or detached spawn."""
    resolved_target = target_directory.resolve()
    if resolve_enclosing_parent_session_dir(resolved_target) is not None:
        return False
    rec = await asyncio.to_thread(WorkflowRunner.read_workflow_session, resolved_target)
    if rec is not None and rec.get("state") == WorkflowState.RUNNING.value:
        stop = (
            None if wake_running_host else await asyncio.to_thread(read_task_stop, resolved_target)
        )
        if wake_running_host or (stop is not None and stop.is_budget_limit):
            await asyncio.to_thread(
                write_private_text,
                WorkflowRunner.resume_request_path(resolved_target),
                "resume\n",
            )
            return True
        return False
    if rec is not None and (rec.get("remote_ssh_target") or rec.get("standby_live")):
        await asyncio.to_thread(
            write_private_text,
            WorkflowRunner.resume_request_path(resolved_target),
            "resume\n",
        )
    else:
        await asyncio.to_thread(
            spawn_detached_session_resume,
            resolved_target.name,
            resolved_target.parent,
        )
    return True


async def resume_root_session(
    root_session_directory: Path,
    *,
    root_standby_live: bool,
    wake_running_host: bool = False,
) -> float:
    """Resume a paused or standby root workflow session and return the UI refresh delay in seconds."""
    existing = await asyncio.to_thread(WorkflowRunner.read_workflow_session, root_session_directory)
    existing_running = existing is not None and existing.get("state") == WorkflowState.RUNNING.value
    existing_task_stop = (
        await asyncio.to_thread(read_task_stop, root_session_directory)
        if existing_running and not wake_running_host
        else None
    )
    if (
        root_standby_live
        or (existing is not None and bool(existing.get("remote_ssh_target")))
        or (
            existing_running
            and (
                wake_running_host
                or (existing_task_stop is not None and existing_task_stop.is_budget_limit)
            )
        )
    ):
        await asyncio.to_thread(
            write_private_text,
            WorkflowRunner.resume_request_path(root_session_directory),
            "resume\n",
        )
        return 0.3

    from forersi.cli.parser import parse_args
    from forersi.sessions.host import start_interactive_host
    from forersi.sessions.manager import session_startup
    from forersi.sessions.portability import rebase_relocated_session_directory

    session_name = root_session_directory.name
    workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or "w1"
    output_dir = root_session_directory.parent
    host_args = ["--session", session_name, "--output-dir", str(output_dir)]
    cfg = parse_args(["resume", *host_args])
    cfg.output_dir = output_dir
    record_path = WorkflowRunner.session_record_path(output_dir, session_name)
    with session_startup(session_name):
        await asyncio.to_thread(
            rebase_relocated_session_directory,
            root_session_directory,
            output_dir=output_dir,
        )
        current = await asyncio.to_thread(
            WorkflowRunner.read_workflow_session, root_session_directory
        )
        if current is not None and current.get("state") == WorkflowState.RUNNING.value:
            return 0.1
        if current is not None and (
            current.get("standby_live") or current.get("remote_ssh_target")
        ):
            await asyncio.to_thread(
                write_private_text,
                WorkflowRunner.resume_request_path(root_session_directory),
                "resume\n",
            )
            return 0.3
        await start_interactive_host(cfg, record_path, workspace_id, host_args, mode="resume")
    return 0.3


async def terminate_root_session(
    root_session_directory: Path,
    *,
    root_workflow_state: WorkflowState | None,
    root_standby_live: bool,
) -> None:
    """Request terminal completion on a live root session or finalize a paused root session offline."""
    existing = await asyncio.to_thread(WorkflowRunner.read_workflow_session, root_session_directory)
    is_live = (
        root_workflow_state == WorkflowState.RUNNING
        or root_standby_live
        or (
            existing is not None
            and (
                existing.get("state") == WorkflowState.RUNNING.value
                or bool(existing.get("standby_live"))
                or bool(existing.get("remote_ssh_target"))
            )
        )
    )
    if is_live:
        await asyncio.to_thread(
            write_private_text,
            WorkflowRunner.stop_request_path(root_session_directory),
            "finish\n",
        )
        return
    workflow_cls = await asyncio.to_thread(
        WorkflowRunner.resolve_saved_workflow_class, root_session_directory
    )
    await workflow_cls.finalize_paused_session_stop(root_session_directory, "Stopped from UI")


def write_coordinator_rotate_request(session_directory: Path, agent_name: str) -> None:
    """Write a one-shot Coordinator conversation refresh request file privately (`0o600`)."""
    request_file = BaseWorkflow.coordinator_rotate_request_path(session_directory)
    with suppress(OSError):
        request_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(request_file, f"{agent_name}\n")


def set_session_quota_auto_resume(session_directory: Path, enabled: bool) -> None:
    """Persist the per-session quota auto-resume toggle and reconcile recovery helpers."""
    set_quota_auto_resume_enabled(session_directory, enabled)


def sync_task_store_usage(task_store: Task, usage: SessionUsageSummary) -> None:
    """Mirror live `SessionUsageSummary` totals and per-harness counters onto `task_store`."""
    total = usage.total
    task_store.sync_usage(
        total_tokens=total.total_tokens,
        cost_usd=total.cost_usd,
        by_harness=usage.by_harness,
        priced_tokens=total.priced_tokens,
        unpriced_tokens=total.unpriced_tokens,
    )


def _extend_budget_sync(
    target_dir: Path,
    diagnostic_kind: str,
    viewed_dir: Path,
    viewed_usage: SessionUsageSummary,
) -> str | None:
    resolved_target = target_dir.resolve()
    eff = _bp.resolve_effective_session_budget_and_usage(
        resolved_target,
        own_usage=viewed_usage if resolved_target == viewed_dir.resolve() else None,
    )
    authoritative_dir = eff.authoritative_session_directory
    store = Task(authoritative_dir, auto_start_clock=False)
    rev = store.current_task
    if rev is None and authoritative_dir != resolved_target:
        authoritative_dir = resolved_target
        store = Task(resolved_target, auto_start_clock=False)
        rev = store.current_task
    if rev is None:
        return None
    constraints = rev.task_submission.constraints
    usage = eff.combined_usage
    step = _bp.DEFAULT_COMBINED_COST_BUDGET_USD
    if diagnostic_kind == "deadline":
        new_time = round(
            max(
                constraints.time_budget or 0.0,
                store.elapsed_seconds,
                eff.effective_elapsed_seconds,
            )
            + 7200.0,
            1,
        )
        updated_constraints = constraints.model_copy(update={"time_budget": new_time})
    else:
        total_cost = usage.total.cost_usd
        total_tokens = usage.total.total_tokens
        cost_exhausted, token_exhausted = _bp.exhausted_budget_axes(eff.budgets, usage)
        updates: dict[str, object] = {}
        if constraints.cost_budget is not None and (
            total_cost >= constraints.cost_budget or cost_exhausted
        ):
            updates["cost_budget"] = round(max(constraints.cost_budget, total_cost) + step, 2)
        if constraints.token_budget is not None and (
            total_tokens >= constraints.token_budget or token_exhausted
        ):
            updates["token_budget"] = max(constraints.token_budget, total_tokens) + 500_000_000
        normalized_usage = normalize_harness_usage_map(usage.by_harness)
        harness_budgets: dict[str, HarnessBudget] = {}
        mutated_harness = False
        for harness_key, cap in constraints.normalized_harness_budgets().items():
            harness_usage = normalized_usage.get(harness_key)
            used_cost = harness_usage.cost_usd if harness_usage else 0.0
            used_tokens = harness_usage.total_tokens if harness_usage else 0
            new_cost_cap, new_token_cap = cap.cost_budget, cap.token_budget
            if new_cost_cap is not None and used_cost >= new_cost_cap:
                mutated_harness = True
                new_cost_cap = round(max(new_cost_cap, used_cost) + step, 2)
            if new_token_cap is not None and used_tokens >= new_token_cap:
                mutated_harness = True
                new_token_cap = max(new_token_cap, used_tokens) + 500_000_000
            harness_budgets[harness_key] = HarnessBudget(
                token_budget=new_token_cap,
                cost_budget=new_cost_cap,
            )
        if mutated_harness:
            updates["harness_budgets"] = harness_budgets
        if not updates:
            if constraints.token_budget is not None and constraints.cost_budget is None:
                updates["token_budget"] = max(constraints.token_budget, total_tokens) + 500_000_000
            else:
                updates["cost_budget"] = round(
                    max(constraints.cost_budget or 0.0, total_cost) + step, 2
                )
        updated_constraints = constraints.model_copy(update=updates)
    sync_task_store_usage(store, usage)
    try:
        store.publish_task(
            rev.task_submission.model_copy(update={"constraints": updated_constraints}),
            allow_clear_stop=True,
        )
    except ValueError as err:
        return str(err)
    for inner_dir in eff.managed_inner_directories:
        if inner_dir != authoritative_dir and inner_dir.is_dir():
            inner_task = Task(inner_dir, auto_start_clock=False)
            if inner_task.recorded_stop and inner_task.recorded_stop.is_budget_limit:
                inner_task.clear_stop()
    return None


async def extend_paused_session_budget(
    target_directory: Path,
    *,
    diagnostic_kind: str,
    viewed_directory: Path,
    viewed_usage: SessionUsageSummary,
) -> str | None:
    """Extend an exhausted deadline/budget cap on `target_directory` and clear budget stops."""
    return await asyncio.to_thread(
        _extend_budget_sync,
        target_directory,
        diagnostic_kind,
        viewed_directory,
        viewed_usage,
    )


def persist_session_budget_revision(
    *,
    session_directory: Path,
    output_dir: Path,
    updated_submission: TaskSubmission,
    record_updates: dict[str, object],
    is_remote_ssh: bool,
    auto_resume_on_quota: bool,
    workflow_state: WorkflowState | None,
    resume_after: bool,
    pause_diag_kind: str | None,
    pause_at_cost_usd: float | None = None,
    intent_note: str = "",
) -> TaskRevision:
    """Sync usage, publish `updated_submission`, update `workflow.json`, `--pause-after-cost`, and intent."""
    resolved_session = session_directory.resolve()
    eff = _bp.resolve_effective_session_budget_and_usage(resolved_session)
    authoritative_dir = eff.authoritative_session_directory
    fresh_task = Task(resolved_session, auto_start_clock=False)
    sync_task_store_usage(fresh_task, eff.combined_usage)
    allow_clear_stop = bool(
        resume_after
        or (
            workflow_state != WorkflowState.RUNNING
            and fresh_task.recorded_stop is not None
            and fresh_task.recorded_stop.is_budget_limit
        )
    )
    auth_stop_cleared = True
    if eff.is_coupled and authoritative_dir != resolved_session:
        auth_task = Task(authoritative_dir, auto_start_clock=False)
        sync_task_store_usage(auth_task, eff.combined_usage)
        if (auth_rev := auth_task.current_task) is not None:
            cap_updates = {
                "cost_budget": updated_submission.constraints.cost_budget,
                "token_budget": updated_submission.constraints.token_budget,
                "time_budget": updated_submission.constraints.time_budget,
                "harness_budgets": dict(updated_submission.constraints.harness_budgets),
            }
            auth_sub = auth_rev.task_submission.model_copy(
                update={
                    "constraints": auth_rev.task_submission.constraints.model_copy(
                        update=cap_updates
                    )
                }
            )
            auth_clear_stop = bool(
                allow_clear_stop
                or (auth_task.recorded_stop is not None and auth_task.recorded_stop.is_budget_limit)
            )
            auth_task.publish_task(auth_sub, allow_clear_stop=auth_clear_stop)
            auth_stop_cleared = auth_task.recorded_stop is None
    revision = fresh_task.publish_task(updated_submission, allow_clear_stop=allow_clear_stop)
    if auth_stop_cleared and fresh_task.recorded_stop is None:
        for inner_dir in eff.managed_inner_directories:
            if inner_dir != resolved_session and inner_dir.is_dir():
                inner_task = Task(inner_dir, auto_start_clock=False)
                if inner_task.recorded_stop and inner_task.recorded_stop.is_budget_limit:
                    inner_task.clear_stop()
    WorkflowRunner.update_session_record_fields(
        session_directory, record_updates, output_dir=output_dir
    )
    write_operator_pause_state(
        session_directory,
        pause_at_cost_usd=pause_at_cost_usd,
    )
    if cleaned_intent := intent_note.strip():
        record_operator_intent(
            session_directory,
            source="Operator intent update (TUI)",
            note=cleaned_intent,
        )
        enqueue_coordinator_event(
            session_directory,
            kind="intent_notice",
            summary=cleaned_intent,
            source="Operator intent update (TUI)",
            relay_to_team=True,
        )
    if not is_remote_ssh:
        if auto_resume_on_quota:
            if workflow_state == WorkflowState.RUNNING:
                spawn_detached_host_guardian(session_directory.name, session_directory)
            elif not resume_after and pause_diag_kind == "quota":
                spawn_detached_quota_resume_watcher(session_directory.name, session_directory)
        else:
            stop_detached_recovery_helpers(session_directory)
    return revision
