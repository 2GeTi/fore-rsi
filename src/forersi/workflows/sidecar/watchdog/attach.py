# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Resident lifecycle mounting `SidecarWatchdogWorkflow` onto `TaskPoolWorkflow` parents."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_allocation_model,
)
from forersi.agent_runtimes.usage.summary import SessionUsageSummary
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes._run_settlement import drain_tasks_uncancelled
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskSubmission
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    is_outer_supervising_session,
    read_parent_outer_session_dir,
)
from forersi.workflow_runtimes.subworkflows import (
    is_attached_parent_stopping,
    reclaim_disabled_subworkflow_if_empty,
    stop_attached_subworkflow_task,
    subworkflows_directory,
)

from .tools import AuditorAgent
from .watchdog_loop import consume_cross_process_watchdog_inbox
from .workflow import SidecarWatchdogWorkflow

if TYPE_CHECKING:
    from collections.abc import Sequence

    from forersi.agent_runtimes.tools.tool_mcp import AgentTool
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "ATTACHED_WATCHDOG_SIDECAR_NAME",
    "build_watchdog_sidecar_submission",
    "resolve_attached_watchdog_extra_tools",
    "run_attached_watchdog_sidecar",
]

ATTACHED_WATCHDOG_SIDECAR_NAME = "sidecar-watchdog"
_OUTER_WATCHDOG_INBOX_POLL_SECONDS = 1.5
_MUTATING_EXTRA_TOOL_PREFIXES: tuple[str, ...] = (
    "submit_",
    "commit_",
    "claim_",
    "release_",
    "record_",
    "write_",
    "update_",
    "delete_",
    "remove_",
    "set_",
    "stop_",
    "resume_",
    "switch_",
    "request_",
    "complete_",
)


class _ReadOnlyCheckerRoleProbe:
    """Delegate attribute access to `AuditorAgent` while probing `role_name == 'Checker'` inspection tools."""

    role_name = "Checker"
    activity_kind = "verification"

    def __init__(self, agent: BaseAgent) -> None:
        self._agent = agent

    def __getattr__(self, name: str) -> object:
        return getattr(self._agent, name)


def resolve_attached_watchdog_extra_tools(
    parent: TaskPoolWorkflow | None,
    agent: BaseAgent,
) -> tuple[AgentTool, ...]:
    """Forward read-only inspection tools exposed by `parent.extra_role_tools(...)` onto attached `Watchdog`.

    Checks `parent.extra_role_tools(agent)` directly first (`role_name == 'Watchdog'`). When empty,
    falls back to probing `role_name == 'Checker'` so custom workflows that gated read-only
    sandbox inspection helpers on `'Checker'` also equip `Watchdog` without leaking `'Explorer'`
    mutation tools.
    """
    if parent is None:
        return ()
    raw_tools: Sequence[AgentTool] = tuple(parent.extra_role_tools(agent))
    used_checker_fallback = False
    if not raw_tools:
        checker_probe: Any = _ReadOnlyCheckerRoleProbe(agent)
        raw_tools = tuple(parent.extra_role_tools(checker_probe))
        used_checker_fallback = True
    selected: list[AgentTool] = []
    seen_names: set[str] = set()
    for tool in raw_tools:
        if not callable(tool):
            continue
        if getattr(tool, "readonly", True) is False:
            continue
        name = getattr(tool, "__name__", "")
        if not name or name in seen_names:
            continue
        if used_checker_fallback and name.lower().startswith(_MUTATING_EXTRA_TOOL_PREFIXES):
            continue
        seen_names.add(name)
        selected.append(tool)
    return tuple(selected)


async def run_attached_watchdog_sidecar(parent: TaskPoolWorkflow) -> None:
    """Supervise `<session>/subworkflows/sidecar-watchdog/` whenever `parent` allocates `Watchdog` quota.

    Called as a background coroutine by `TaskDefaultWorkflow.run_workflow` and
    `ForersiMaintainWorkflow.run_lead_subflow`. Sleeps at zero tokens whenever `Watchdog` quota is
    `0` and stops the attached subworkflow cleanly when the parent session pauses or concludes:

        build_watchdog_sidecar_submission(parent, revision)
            +-- [Watchdog quota == 0] --> 0-token wait on quota_changed / stop_requested
            +-> [Watchdog quota >= 1] --> parent.run_subworkflow(SidecarWatchdogWorkflow)
                                              --> stop cleanly on parent stop or await quota change
    """
    while not is_attached_parent_stopping(parent):
        revision = parent.task.current_task
        submission = (
            build_watchdog_sidecar_submission(parent, revision) if revision is not None else None
        )
        if submission is None:
            if _is_supervised_by_outer_watchdog(parent):
                with suppress(Exception):
                    await consume_cross_process_watchdog_inbox(parent)
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        parent.wait_for_first_signal(
                            parent.agent_scheduler.quota_changed.wait(),
                            parent.stop_requested.wait(),
                            parent.task.wait_for_stop(),
                        ),
                        timeout=_OUTER_WATCHDOG_INBOX_POLL_SECONDS,
                    )
            else:
                await parent.wait_for_first_signal(
                    parent.agent_scheduler.quota_changed.wait(),
                    parent.stop_requested.wait(),
                    parent.task.wait_for_stop(),
                )
            continue

        active_prompts_fn = getattr(parent, "active_prompts_dirs", None)
        prompts_dirs = (
            tuple(Path(p).resolve() for p in active_prompts_fn())
            if callable(active_prompts_fn)
            else tuple(Path(p).resolve() for p in parent.prompts_dirs)
        )
        mounted: list[SidecarWatchdogWorkflow] = []

        def configure(
            sub_base: BaseWorkflow,
            *,
            bound_prompts: tuple[Path, ...] = prompts_dirs,
            bound_rev: int = revision.revision_number if revision else -1,
            bound_allocs: tuple[Any, ...] = tuple(
                submission.agent_team.roles.get(AuditorAgent.role_name, ())
            ),
            bound_mounted: list[SidecarWatchdogWorkflow] = mounted,
        ) -> None:
            assert isinstance(sub_base, SidecarWatchdogWorkflow)
            sub_base.attached_parent = parent
            sub_base.cached_standby_targets = parent.cached_standby_targets
            sub_base.parent_prompts_dirs = bound_prompts
            sub_base.synced_parent_revision = bound_rev
            sub_base.synced_auditor_allocations = bound_allocs
            sub_base.synced_parent_prompts = bound_prompts
            bound_mounted.append(sub_base)

        existing_record = (
            subworkflows_directory(parent.session_directory)
            / ATTACHED_WATCHDOG_SIDECAR_NAME
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        mark_running = getattr(parent, "mark_watchdog_sidecar_running", None)
        if callable(mark_running):
            mark_running(running=True)
        run_task = asyncio.create_task(
            parent.run_subworkflow(
                SidecarWatchdogWorkflow,
                task=submission,
                name=ATTACHED_WATCHDOG_SIDECAR_NAME,
                resume=True if existing_record.is_file() else None,
                configure_workflow=configure,
            )
        )
        stop_watcher = asyncio.create_task(
            parent.wait_for_first_signal(
                parent.stop_requested.wait(),
                parent.task.wait_for_stop(),
            )
        )
        try:
            done, _ = await asyncio.wait(
                {run_task, stop_watcher},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_watcher in done and not run_task.done():
                await stop_attached_subworkflow_task(
                    mounted[0] if mounted else None,
                    run_task,
                    reason="Parent session stopping",
                    completed=parent.is_concluding_as_completed(),
                )
            elif run_task in done:
                try:
                    await run_task
                except Exception as sidecar_err:
                    if callable(mark_running):
                        mark_running(running=False)
                    if is_attached_parent_stopping(parent):
                        return
                    logger.warning(
                        "Attached sidecar-watchdog exited with fault ({}); cooling down 30s without interrupting parent workers.",
                        sidecar_err,
                    )
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            parent.wait_for_first_signal(
                                parent.stop_requested.wait(),
                                parent.task.wait_for_stop(),
                            ),
                            timeout=30.0,
                        )
                    continue
                if callable(mark_running):
                    mark_running(running=False)
                disabled_by_parent = bool(mounted and mounted[0].attached_close_event.is_set())
                if disabled_by_parent and not is_attached_parent_stopping(parent):
                    await reclaim_disabled_subworkflow_if_empty(
                        parent.session_directory,
                        ATTACHED_WATCHDOG_SIDECAR_NAME,
                        terminal_session_name=(
                            parent.terminal_session_name if parent.active_workspace_id else None
                        ),
                    )
                    continue
                if not is_attached_parent_stopping(parent):
                    await parent.wait_for_first_signal(
                        parent.agent_scheduler.quota_changed.wait(),
                        parent.stop_requested.wait(),
                        parent.task.wait_for_stop(),
                    )
        except asyncio.CancelledError:
            await stop_attached_subworkflow_task(
                mounted[0] if mounted else None,
                run_task,
                reason="Parent session stopping",
                completed=parent.is_concluding_as_completed(),
            )
            raise
        finally:
            if callable(mark_running):
                mark_running(running=False)
            await drain_tasks_uncancelled((stop_watcher,), cancel=True)
            await stop_attached_subworkflow_task(
                mounted[0] if mounted else None,
                run_task,
                reason="Parent session stopping",
                completed=parent.is_concluding_as_completed(),
                timeout_seconds=0.0,
            )


def _is_supervised_by_outer_watchdog(parent: TaskPoolWorkflow) -> bool:
    """Return `True` when an enclosing Layer-2 `rsi-default` session owns a unified Watchdog."""
    outer_dir = read_parent_outer_session_dir(parent.session_directory)
    if outer_dir is None or outer_dir.resolve() == parent.session_directory.resolve():
        return False
    return (outer_dir / "subworkflows" / ATTACHED_WATCHDOG_SIDECAR_NAME).is_dir() or (
        is_outer_supervising_session(outer_dir, SessionUsageSummary())
    )


def build_watchdog_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
    *,
    allow_zero_quota: bool = False,
) -> TaskSubmission | None:
    """Derive a budget-neutral `TaskSubmission` for `SidecarWatchdogWorkflow`, or `None` if disabled.

    Preserves operator/config-specified `Watchdog` model allocations verbatim (compatible with
    Pillar 1's zero-hardcoded-model rule) and skips spawning a duplicate inner Watchdog when an
    enclosing Layer-2 `rsi-default` session already supervises both layers with one unified Watchdog.
    """
    if _is_supervised_by_outer_watchdog(parent) and not allow_zero_quota:
        return None
    parent_sub = revision.task_submission
    effective_roles = parent.effective_revision_team_roles(revision)
    raw_watchdog_allocs = list(effective_roles.get("Watchdog", ()))
    if not any(alloc.quota != 0 for alloc in raw_watchdog_allocs) and not allow_zero_quota:
        return None

    auditor_allocs = [
        alloc.model_copy(
            update={
                "quota": 1 if alloc.quota != 0 else 0,
                "specialty": "",
                "skills": (),
                "knowledge": (),
            }
        )
        for alloc in raw_watchdog_allocs
    ]
    default_harness = canonical_harness_name(parent.default_agent_config.harness)
    seen_models = {
        (
            canonical_harness_name(a.harness) if a.harness is not None else default_harness,
            a.model,
            a.effort,
        )
        for a in auditor_allocs
    }
    for donor_role, donor_allocs in effective_roles.items():
        if donor_role in ("Coordinator", "Watchdog"):
            continue
        for donor in donor_allocs:
            donor_key = (
                canonical_harness_name(donor.harness)
                if donor.harness is not None
                else default_harness,
                donor.model,
                donor.effort,
            )
            if donor_key in seen_models:
                continue
            seen_models.add(donor_key)
            auditor_allocs.append(
                donor.model_copy(
                    update={"quota": 0, "specialty": "", "skills": (), "knowledge": ()}
                )
            )
    if not auditor_allocs:
        fallback_model = parent.config.entry_model or default_harness_allocation_model(
            default_harness,
            session_directory=parent.session_directory,
        )
        auditor_allocs.append(
            AgentAllocation(
                harness=default_harness,
                model=fallback_model,
                effort=parent.config.entry_effort
                or default_effort_for_harness_model(
                    default_harness,
                    fallback_model,
                    session_directory=parent.session_directory,
                ),
                quota=0,
            )
        )
    sidecar_team = parent_sub.agent_team.model_copy(
        update={
            "roles": {
                AuditorAgent.role_name: auditor_allocs,
            },
        }
    )
    sidecar_constraints = parent_sub.constraints.model_copy(
        update={"time_budget": None, "token_budget": None, "cost_budget": None}
    )
    return parent_sub.model_copy(
        update={"agent_team": sidecar_team, "constraints": sidecar_constraints}
    )
