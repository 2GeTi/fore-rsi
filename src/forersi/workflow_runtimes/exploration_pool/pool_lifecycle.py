# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Standby/resume/stop control watchers, offline stop finalization, and checkpoint recovery.

Owns the shared session control loops and recovery routines invoked by `TaskDefaultWorkflow`,
`LeadCheckerPoolWorkflow`, and `TaskPoolWorkflow.finalize_paused_session_stop`:

    `start_coordinator_or_standby`
        +-- `workflow.standby` --> shift viewport to `Work progress` -> mount dormant panes & `PAUSED` Coordinator
        +-- active launch      --> focus entry `Coordinator` (+ mount saved panes on `resume`)

    `watch_stop_requests` (0.1s loop)
        --> poll external `TaskRevision` & `operator_pause.json`
        --> drain external knowledge-curation requests & non-resident Coordinator events
        --> step `workflow.budget_guard` off-loop coupled budget polling & quota recovery
        --> consume `.stop-request` (`pause` | `finish`) -> `workflow.request_operator_stop`

    `watch_resume_requests` (standby loop)
        --> consume `.resume-request` -> auto-activate or wake `Coordinator` pane
        --> exit cleanly when standby has no attached client

    `finalize_paused_pool_session_stop`
        --> record operator `TaskStop` -> retire unfinished pool items (preserving valid `#0`)
        --> cleanup leases & reset paused checkpoint -> reclaim workspaces & render final `report.md`
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import find_saved_member_harnesses, get_agent_runtime_class
from forersi.agent_runtimes.pane_state import member_pane_key
from forersi.agent_runtimes.usage.saved_transcript import mount_saved_member_panes
from forersi.agent_runtimes.usage.summary import normalize_short_harness
from forersi.config import Config, WorkflowConfig
from forersi.sessions.location import rebase_session_internal_path
from forersi.utils.paths import read_json_object, write_private_text
from forersi.utils.terminal import call_terminal_rpc, run_terminal, terminal_session_snapshot
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import (
    coordinator_events_path,
    pop_coordinator_events,
)
from forersi.workflow_runtimes.exploration_pool.task import Task, check_team_backends_ready
from forersi.workflow_runtimes.exploration_pool.task_state import (
    knowledge_curation_requests_path,
    pop_knowledge_curation_request,
)
from forersi.workflow_runtimes.handoffs.turn_errors import TURN_RUNTIME_EXCEPTIONS
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeStore,
    discover_persisted_session_knowledge_roots,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import redact_worker_budget_figures
from forersi.workflow_runtimes.monitoring.member_snapshot import read_preserved_pause_member_states
from forersi.workflow_runtimes.runtime.session_records import (
    resume_request_path,
    session_record_file,
    stop_request_path,
)
from forersi.workflow_runtimes.types import BASELINE_ID, WorkflowState
from forersi.workflow_runtimes.workspaces.reclamation import reclaim_retired_workspaces

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

SESSION_RECOVERY_COALESCE_KEY = "session_recovery"

__all__ = [
    "SESSION_RECOVERY_COALESCE_KEY",
    "build_resume_notice",
    "collect_checkpoint_retired_records",
    "finalize_paused_pool_session_stop",
    "prompt_coordinator_for_resume_decision",
    "restore_common_checkpoint_fields",
    "start_coordinator_or_standby",
    "watch_resume_requests",
    "watch_stop_requests",
]


async def start_coordinator_or_standby[CoordinatorT: BaseAgent](
    workflow: TaskPoolWorkflow,
    coordinator_class: type[CoordinatorT],
    workspace_id: str,
    *,
    saved_coordinator_name: str | None = None,
) -> CoordinatorT:
    """Start `coordinator_class` live, or mount dormant standby panes when `workflow.standby` is set.

    Called by `TaskDefaultWorkflow.run_workflow` and `LeadCheckerPoolWorkflow.run_workflow` during
    session startup. Shifts attached viewport focus to `Work progress` before mounting a dormant
    standby Coordinator so clicking `coordinator` reliably triggers `pane.focused` activation.
    """
    is_completed_standby = workflow.standby and workflow.prior_state == WorkflowState.COMPLETED
    if workflow.standby:
        expected_coord = saved_coordinator_name or coordinator_class.role_name.lower()
        global_wg = workflow.workgroups.global_workgroup.workgroup_name
        base_coord_key = member_pane_key(global_wg, expected_coord)
        coord_key = (
            f"forersi.inner.{workflow.subworkflow_pane_prefix}.{base_coord_key}"
            if workflow.subworkflow_pane_prefix
            else base_coord_key
        )
        await _focus_work_progress_if_viewing_key(workflow, coord_key)
        active_paused = set() if is_completed_standby else workflow.paused_checkpoint_members()
        preserved_states = read_preserved_pause_member_states(
            workflow.runtime_directory,
            active_paused_members=active_paused,
        )
        if is_completed_standby:
            preserved_states = {pair: st for pair, st in preserved_states.items() if st == "failed"}
        prior_coord_state = preserved_states.get((global_wg, expected_coord))
        if prior_coord_state == "failed":
            coord_initial_state = AgentState.FAILED
        elif is_completed_standby:
            coord_initial_state = AgentState.RETIRED
        elif prior_coord_state == "quota_exhausted":
            coord_initial_state = AgentState.QUOTA_EXHAUSTED
        else:
            coord_initial_state = AgentState.PAUSED
            if prior_coord_state == "auth_required":
                entry_harness = normalize_short_harness(
                    get_agent_runtime_class(workflow.default_agent_config.harness).harness_name
                )
                if entry_harness:
                    workflow.auth_required_harnesses.add(entry_harness)
        coordinator, _ = await asyncio.gather(
            workflow.start_entry_agent(
                coordinator_class,
                workspace_id,
                focus_pane=False,
                dormant=True,
                initial_state=coord_initial_state,
            ),
            mount_saved_member_panes(
                workflow.terminal_session_name,
                workflow.session_directory,
                workspace_id,
                paused_members=active_paused,
                member_states=preserved_states or None,
                role_configs=workflow.saved_standby_role_configs(),
                skip_members=((global_wg, expected_coord),),
                inner_session_name=workflow.subworkflow_pane_prefix,
            ),
        )
        coordinator.on_entry_activated = lambda: _on_standby_coordinator_activated(workflow)
    else:
        coordinator = await workflow.start_entry_agent(
            coordinator_class,
            workspace_id,
            focus_pane=(workflow.subworkflow_pane_prefix is None),
            initial_state=None,
        )
        if workflow.resume:
            live_states = workflow.saved_live_member_states()
            fallback_state = (
                "retired" if (live_states or workflow.paused_checkpoint_members()) else "sleeping"
            )
            await mount_saved_member_panes(
                workflow.terminal_session_name,
                workflow.session_directory,
                workspace_id,
                member_states=live_states,
                default_state=fallback_state,
                role_configs=workflow.saved_standby_role_configs(),
                skip_members=(
                    (
                        workflow.workgroups.global_workgroup.workgroup_name,
                        coordinator.agent_name,
                    ),
                ),
                inner_session_name=workflow.subworkflow_pane_prefix,
            )
    workflow.coordinator = coordinator
    workflow.workgroups.global_workgroup.saved_agent_names[coordinator_class.role_name] = (
        coordinator.agent_name
    )
    if workflow.standby:
        if is_completed_standby:
            workflow.publish_agent_states(completed_all=True)
        else:
            workflow.publish_agent_states(paused_all=True)
    else:
        workflow.save_checkpoint()
        workflow.publish_agent_states()
    return coordinator


async def watch_stop_requests(workflow: TaskPoolWorkflow) -> None:
    """Watch `<session>/runtime/.stop-request` at 0.1s while stepping off-loop coupled budget scans.

    Called as a `subflow_tasks` background coroutine by `TaskDefaultWorkflow.run_workflow` and
    `LeadCheckerPoolWorkflow.run_workflow`. Cancels and drains any in-flight background coupled
    budget poll task on exit.
    """
    request_file = stop_request_path(workflow.session_directory)
    coord_events_file = coordinator_events_path(workflow.session_directory)
    last_quota_reconcile_mono = 0.0
    last_coupled_budget_mono = 0.0
    workflow.budget_guard.begin_watcher()
    try:
        while not workflow.shutting_down:
            now_mono = time.monotonic()
            await _poll_external_task_revision(workflow)
            workflow.budget_guard.sync_external_pause_at_cost()
            if workflow.active_event.is_set() and not workflow.shutting_down:
                _drain_external_knowledge_curation_requests(workflow)
                if (
                    now_mono - last_quota_reconcile_mono
                    >= workflow.QUOTA_RECOVERY_POLL_INTERVAL_SECONDS
                ):
                    last_quota_reconcile_mono = now_mono
                    await workflow.reconcile_live_quota_recovery()
                last_coupled_budget_mono = workflow.budget_guard.step_background_poll(
                    now_mono,
                    last_coupled_budget_mono,
                )

            if not workflow.shutting_down and coord_events_file.is_file():
                if workflow.is_resident_coordinator_enabled():
                    workflow.coordinator_wake_event.set()
                else:
                    await _drain_coordinator_events_if_non_resident(workflow)
            if workflow.shutting_down or workflow.run_settlement.is_latched:
                return
            if request_file.is_file():
                try:
                    raw = request_file.read_text(encoding="utf-8", errors="replace").strip().lower()
                except OSError:
                    raw = "pause"
                finally:
                    request_file.unlink(missing_ok=True)
                if workflow.shutting_down or workflow.run_settlement.is_latched:
                    return
                finish_task = raw == "finish"
                reason = "Stopped from UI" if finish_task else "Paused from UI"
                workflow.request_operator_stop(reason, finish_task=finish_task)
                return
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)
    finally:
        await workflow.budget_guard.cancel_background_poll()


async def watch_resume_requests(workflow: TaskPoolWorkflow) -> None:
    """Watch `<session>/runtime/.resume-request` and client presence while in standby."""
    request_file = resume_request_path(workflow.session_directory)
    while not workflow.active_event.is_set() and not workflow.shutting_down:
        await _poll_external_task_revision(workflow)
        if request_file.is_file():
            try:
                try:
                    req_mode = (
                        request_file.read_text(encoding="utf-8", errors="replace").strip().lower()
                    )
                except OSError:
                    req_mode = "resume"
                can_auto_run = (
                    req_mode != "coordinator"
                    and (workflow.task.current_task is not None or workflow.config.task is not None)
                    and workflow.task.recorded_stop is None
                    and workflow.prior_state != WorkflowState.COMPLETED
                )
                if can_auto_run:
                    problem = await check_team_backends_ready(workflow)
                    if problem is None:
                        await workflow.activate_from_coordinator(
                            preserve_pause_at_cost=(
                                req_mode in ("resume_preserve_pause", "auto_resume")
                            )
                        )
                        return
                    if workflow.coordinator is not None:
                        workflow.coordinator.add_to_inbox(
                            f"Cannot auto-resume session: {problem} Run `forersi resume` in a "
                            "terminal to authenticate interactively, or update `agent_team.roles` "
                            "with `submit_task`."
                        )
                if workflow.coordinator is not None:
                    await workflow.coordinator.agent_runtime.activate_for_viewer()
                    workflow.set_harness_auth_required(
                        workflow.coordinator.agent_runtime.harness_name,
                        False,
                    )
                    if workflow.coordinator.state in (
                        AgentState.PAUSED,
                        AgentState.QUOTA_EXHAUSTED,
                        AgentState.FAILED,
                        AgentState.RETIRED,
                    ):
                        await workflow.coordinator.set_state(AgentState.READY)
                    else:
                        workflow.publish_agent_states()
                        await workflow.coordinator.agent_runtime.publish_agent_state_to_pane(
                            workflow.effective_sidebar_state(workflow.coordinator)
                        )
                    terminal_id = workflow.coordinator.agent_runtime.terminal_id
                    if terminal_id is not None:
                        await run_terminal(
                            ["agent", "focus", terminal_id],
                            workflow.coordinator.agent_runtime.terminal_session_name,
                            capture_output=True,
                        )
                    if not workflow.resume_guidance_sent:
                        workflow.subflow_tasks.create_task(
                            prompt_coordinator_for_resume_decision(workflow)
                        )
            finally:
                request_file.unlink(missing_ok=True)
        if await workflow.should_exit_unattached_standby(is_active=workflow.active_event.is_set()):
            workflow.stop_requested.set()
            return
        await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)


def build_resume_notice(
    workflow: TaskPoolWorkflow,
    needs_operator_update: bool,
    *,
    default_completion_reason: str = "Prior workflow run finished.",
    idle_resume_actions: str = "call `resume_workflow` or `submit_task` to continue.",
) -> str:
    """Build a concise natural recovery note orienting the resumed `Coordinator`."""
    revision = workflow.task.current_task
    rev_clause = (
        f" on task revision {revision.revision_number} (`{revision.revision_file_path.resolve()}`)"
        if revision is not None
        else " before any task submission was accepted"
    )
    recorded_stop = workflow.task.recorded_stop
    reason = (
        recorded_stop.reason
        if recorded_stop is not None
        else (workflow.stop_reason or default_completion_reason)
    ).rstrip(".")
    if recorded_stop is None:
        next_action = idle_resume_actions
    elif recorded_stop.cause == "operator":
        next_action = (
            "call `resume_workflow` to continue under the current task, or `submit_task` "
            "to revise requirements."
        )
    elif recorded_stop.cause in ("deadline", "budget"):
        next_action = (
            "call `submit_task` with an updated `time_budget`, `token_budget`, "
            "or `cost_budget` to continue."
        )
    else:
        next_action = "call `submit_task` with updated `stop_conditions` or budgets to continue."
    if workflow.standby:
        return (
            f"We are paused in standby{rev_clause} ({reason}). "
            "Team execution stays paused until the user confirms how they would like to "
            f"proceed; once confirmed, {next_action}"
        )
    if needs_operator_update:
        return (
            f"This session previously stopped{rev_clause} ({reason}). "
            f"Wait for the user's instructions, then {next_action}"
        )
    return (
        f"Session resumed{rev_clause}; in-flight workgroups and tasks are "
        "continuing where they left off."
    )


async def prompt_coordinator_for_resume_decision(workflow: TaskPoolWorkflow) -> None:
    """Greet the operator in the Coordinator pane when a stopped/completed task needs guidance."""
    coordinator = workflow.coordinator
    if (
        workflow.resume_guidance_sent
        or coordinator is None
        or workflow.shutting_down
        or workflow.active_event.is_set()
    ):
        return
    workflow.resume_guidance_sent = True
    coordinator.inbox = [
        entry
        for entry in coordinator.inbox
        if entry.get("coalesce_key") != SESSION_RECOVERY_COALESCE_KEY
    ]
    notice = build_resume_notice(workflow, needs_operator_update=True)
    prompt = (
        f"{notice}\n\n"
        "Briefly summarize in 1-2 sentences why this session previously stopped and ask the "
        "user how they would like to proceed (do not call `resume_workflow` or `submit_task` "
        "until the user confirms their choice)."
    )
    while not workflow.shutting_down:
        try:
            await coordinator.run_unstructured_turn(prompt, step="resume_guidance")
            break
        except TURN_RUNTIME_EXCEPTIONS as error:
            if await coordinator.try_recover_coordinator_quota(error):
                continue
            logger.warning("Coordinator resume greeting skipped after turn error: {}", error)
            break


async def finalize_paused_pool_session_stop(
    workflow_cls: type[TaskPoolWorkflow],
    session_directory: Path,
    reason: str,
) -> None:
    """Finalize an already-paused pool session offline from `forersi stop` or the UI.

    Called by `TaskPoolWorkflow.finalize_paused_session_stop`. Records an operator `TaskStop`,
    retires unfinished pool items (preserving a valid `#0` baseline as `mature`), tears down
    stopped resources, clears paused checkpoint state, reclaims retired checkouts, and renders the
    final `<session>/report.md`.
    """
    task = Task(session_directory, auto_start_clock=False)
    if task.current_task is None:
        return
    stop = task.record_operator_stop(reason.strip())
    db_path = session_directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    has_owned_pool = workflow_cls.owns_exploration_pool or db_path.is_file()
    pool = ExplorationPool(
        session_directory,
        read_only=not has_owned_pool,
        elapsed_clock=lambda: task.elapsed_seconds,
    )
    if has_owned_pool:
        pool.clear_open_active_work_spans()
        worker_stop_reason = redact_worker_budget_figures(stop.reason)
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = (
                    workflow_cls.owns_exploration_pool
                    and item.exploration_id == BASELINE_ID
                    and (
                        not item.experiment_spec
                        or any(m.status == "valid" for m in item.measurements)
                    )
                )
                pool.update(
                    item.exploration_id,
                    status="mature" if baseline_ok else "retired",
                    branch_stop_reason=worker_stop_reason,
                )
    await workflow_cls.cleanup_stopped_session_resources(
        session_directory,
        reason=f"Workflow finalized (operator): {stop.reason}",
        retire=True,
    )
    workflow_cls.reset_paused_stop_checkpoint(session_directory)
    await asyncio.to_thread(
        _finalize_stopped_pool_artifacts,
        workflow_cls,
        session_directory,
        pool,
        task.current_task.task_submission.goal,
        stop.reason,
    )


def collect_checkpoint_retired_records(
    workflow: TaskPoolWorkflow,
    seed_records: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Merge persisted `seed_records` with live `workgroup.retired_records` owning saved transcripts."""
    retired_records: dict[str, list[str]] = {
        name: list(paths) for name, paths in seed_records.items()
    }
    for group in tuple(workflow.workgroups.values()):
        for name, paths in tuple(group.retired_records.items()):
            wg_part, sep, ag_part = name.partition("/")
            wg_name = wg_part.strip() if sep and wg_part.strip() else group.workgroup_name
            ag_name = ag_part.strip() if sep else name.strip()
            if paths or (
                wg_name
                and ag_name
                and find_saved_member_harnesses(workflow.session_directory, wg_name, ag_name)
            ):
                retired_records[name] = list(
                    dict.fromkeys((*retired_records.get(name, ()), *(str(p) for p in paths)))
                )
    return retired_records


def restore_common_checkpoint_fields(
    workflow: TaskPoolWorkflow,
    checkpoint: Any,
    *,
    coordinator_role_name: str = "Coordinator",
) -> None:
    """Restore `agent_name_counters`, `retired_records`, `coordinator_name`, and `pending_agent_inboxes`."""
    workflow.coordinator_decision_log = list(getattr(checkpoint, "coordinator_decision_log", ()))
    workflow.coordinator_open_watchpoints = list(
        getattr(checkpoint, "coordinator_open_watchpoints", ())
    )
    workflow.agent_scheduler.agent_name_counters.update(checkpoint.agent_name_counters)
    if checkpoint.coordinator_name:
        workflow.workgroups.global_workgroup.saved_agent_names[coordinator_role_name] = (
            checkpoint.coordinator_name
        )
    for member_name, paths in checkpoint.retired_records.items():
        wg_name, sep, _ = member_name.partition("/")
        group = (
            workflow.workgroups.global_workgroup
            if not sep or wg_name == workflow.config.GLOBAL_WORKGROUP_NAME
            else workflow.workgroups.ensure(wg_name)
        )
        group.retired_records[member_name] = tuple(
            Path(rebase_session_internal_path(p, workflow.session_directory)) for p in paths
        )
    workflow.workgroups.restore_pending_inboxes(checkpoint.pending_agent_inboxes)


# ------------------------------------------------------------------
# Private standby focus, watcher polling, and offline artifact helpers
# ------------------------------------------------------------------


async def _focus_work_progress_if_viewing_key(
    workflow: TaskPoolWorkflow,
    managed_key: str,
) -> None:
    """Move attached viewport focus back to `Work progress` before mounting `managed_key` in standby."""
    session_name = workflow.terminal_session_name
    with suppress(OSError, ValueError, RuntimeError):
        snapshot = await terminal_session_snapshot(session_name)
        if snapshot is None:
            return
        raw_viewed = snapshot.get("viewed_pane_ids")
        raw_panes = snapshot.get("panes")
        if not isinstance(raw_viewed, list) or not isinstance(raw_panes, list):
            return
        viewed_ids = {str(v) for v in raw_viewed}
        coord_pane_id = next(
            (
                str(entry["pane_id"])
                for entry in raw_panes
                if isinstance(entry, dict)
                and entry.get("managed_key") == managed_key
                and entry.get("pane_id")
            ),
            None,
        )
        if coord_pane_id is None or coord_pane_id not in viewed_ids:
            return
        progress_pane_id = next(
            (
                str(entry["pane_id"])
                for entry in raw_panes
                if isinstance(entry, dict)
                and entry.get("managed_key") == Config.WORK_PROGRESS_PANE_KEY
                and entry.get("pane_id")
            ),
            None,
        )
        if (
            progress_pane_id
            and progress_pane_id != coord_pane_id
            and await call_terminal_rpc(session_name, "pane.focus", {"pane_id": progress_pane_id})
            is None
        ):
            await run_terminal(
                ["pane", "focus", progress_pane_id],
                session_name,
                capture_output=True,
            )


def _on_standby_coordinator_activated(workflow: TaskPoolWorkflow) -> None:
    """Greet and orient the user when clicking a dormant standby Coordinator wakes it to `READY`."""
    if (
        workflow.shutting_down
        or workflow.active_event.is_set()
        or workflow.resume_guidance_sent
        or (
            workflow.task.current_task is None
            and workflow.task.recorded_stop is None
            and not workflow.stop_reason
            and workflow.prior_state != WorkflowState.COMPLETED
        )
    ):
        return
    workflow.subflow_tasks.create_task(prompt_coordinator_for_resume_decision(workflow))


async def _poll_external_task_revision(workflow: TaskPoolWorkflow) -> None:
    """Consume any newly persisted external `TaskRevision` across both live and `standby` modes."""
    ext_rev = workflow.task.reload_external_revisions()
    if ext_rev is None or workflow.shutting_down:
        return
    if workflow.active_event.is_set():
        await workflow.on_external_task_revision(ext_rev)
    else:
        await workflow.on_standby_external_task_revision(ext_rev)


def _drain_external_knowledge_curation_requests(workflow: TaskPoolWorkflow) -> bool:
    """Consume cross-process `knowledge_curation_requests.json` once `TaskRevision` #1 is persisted."""
    if workflow.task.current_task is None:
        return False
    if not knowledge_curation_requests_path(workflow.session_directory).is_file():
        return False
    req = pop_knowledge_curation_request(workflow.session_directory)
    if req is None:
        return False
    if req.scout_focuses:
        for idx, focus in enumerate(req.scout_focuses):
            workflow.request_knowledge_curation_flush(
                reason=req.reason,
                scout_focus=focus,
                flush_unsettled_batch=(req.flush_unsettled_batch and idx == 0),
            )
    elif req.flush_unsettled_batch:
        workflow.request_knowledge_curation_flush(
            reason=req.reason,
            scout_focus=None,
            flush_unsettled_batch=True,
        )
    return True


async def _drain_coordinator_events_if_non_resident(workflow: TaskPoolWorkflow) -> int:
    """Drain `intent_notice` rows from `coordinator_events.jsonl` on workflows without resident loop."""
    if (
        workflow.is_resident_coordinator_enabled()
        or workflow.coordinator is None
        or workflow.shutting_down
    ):
        return 0
    if not workflow.active_event.is_set():
        return 0
    try:
        events = await asyncio.to_thread(
            pop_coordinator_events,
            workflow.session_directory,
            kind="intent_notice",
            coalesce_all_of_kind=True,
        )
    except (OSError, TimeoutError) as lock_err:
        logger.warning(
            "Skipping non-resident coordinator event drain due to queue lock/IO error: {}",
            lock_err,
        )
        return 0
    for ev in events:
        workflow.coordinator.deliver_inbox_message(
            ev.summary,
            sender=ev.source,
            coalesce_key=ev.coalesce_key or None,
        )
        if ev.relay_to_team:
            await workflow.relay_operator_intent_update(ev.summary, sender=ev.source)
    return len(events)


def _finalize_stopped_pool_artifacts(
    workflow_cls: type[TaskPoolWorkflow],
    session_directory: Path,
    pool: ExplorationPool,
    goal: str,
    stop_reason: str,
) -> None:
    """Update `runtime/workflow.json`, reclaim retired checkouts, and render final `report.md`."""
    record_path = session_record_file(session_directory)
    try:
        record = read_json_object(record_path)
        if record is not None:
            record["state"] = WorkflowState.STOPPED.value
            record["stop_reason"] = stop_reason
            write_private_text(record_path, json.dumps(record, indent=2) + "\n")
    except OSError as error:
        logger.warning("Failed to finalize workflow record at {}: {}", record_path, error)
    with suppress(OSError):
        coordinator_events_path(session_directory).unlink(missing_ok=True)
        knowledge_curation_requests_path(session_directory).unlink(missing_ok=True)
    reclaim_retired_workspaces(
        pool,
        (session_directory / workflow_cls.WORKSPACES_DIR_NAME).resolve(),
    )
    persisted_roots = discover_persisted_session_knowledge_roots(session_directory)
    workflow_cls.render_session_report(
        pool,
        goal,
        outcome=stop_reason,
        knowledge_store=KnowledgeStore(
            session_directory,
            package_roots=persisted_roots or workflow_cls.knowledge_dirs,
        ),
    )
