# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Scalable `watchdogs` pool (`watchdog-1..W`) driven by anomalies, milestones, and active pool changes.

Deterministic stall/PID/overrun tracking runs continuously in Python background watchers;
`run_watchdog_subflow` wakes `1..W` `WatchdogAgent` members inside the `watchdogs` pool only when
subflows flag structural anomalies, milestone conditions are reached, or active pool state changed
across `effective_watchdog_interval_seconds`—preserving continuous auto-compacted conversations
across audit waves and skipping blind sweeps when zero pool activity occurred.
"""

import asyncio
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.workflow_runtimes.base_agent import (
    AgentState,
    AgentTransientTurnError,
    extract_quota_errors,
)

from ..agents.watchdog.agent import WatchdogAgent
from ..checkpoint import WATCHDOGS_WORKGROUP_NAME

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision
    from forersi.workflow_runtimes.workgroup import Workgroup

    from ..workflow import DefaultWorkflow

__all__ = [
    "WATCHDOG_SHARD_FOCUSES",
    "desired_watchdog_count",
    "pool_audit_signature",
    "reconcile_watchdog_pool_members",
    "run_watchdog_subflow",
    "task_for_review",
    "wait_for_any_event",
]

WATCHDOG_SHARD_FOCUSES: tuple[str, ...] = (
    "Shard 1 (Progress vs #0, strongest node, & expected ceiling; cross-branch evaluation parity; multi-parent synthesis)",
    "Shard 2 (Live physical hardware vs units vs Experimenter quota alignment, queue opportunity cost, warm reuse, & token/compute efficiency)",
    "Shard 3 (Research & code depth, anti-patch-stacking git diff hygiene, mechanism diversity, & knowledge-base compaction)",
)


async def run_watchdog_subflow(workflow: "DefaultWorkflow", workspace_id: str) -> None:
    """Supervise `1..W` `WatchdogAgent` members in `watchdogs` while `Watchdog` quota is nonzero.

    Scheduling and audit flow:
        [Watchdog enabled] --> ensure `watchdogs` pool up to `min(quota, 3)`
            --> wait until early anomaly/milestone wake (after `min_cooldown`) or `interval`
            +-- zero pool changes & no wake reasons --> extend `last_review_at` without LLM call
            +-- anomaly / milestone / active delta  --> run `1..W` shard audits on persistent sessions
            +-- role disabled or quota shrunk       --> park surplus/all `watchdogs` members dormant
    """
    scheduler = workflow.agent_scheduler
    loop = asyncio.get_running_loop()
    resumed_interrupted_audit = workflow.watchdog_audit_in_progress
    if resumed_interrupted_audit:
        workflow.request_watchdog_review("resuming interrupted watchdog review")
    last_review_at = loop.time() - 86400.0 if resumed_interrupted_audit else loop.time()
    last_actual_review_at = loop.time()
    last_audited_sig = pool_audit_signature(workflow)
    group: Workgroup | None = None

    while not workflow.task.submissions_closed and not workflow.task.should_stop:
        task_changed = workflow.task.changed
        quota_changed = scheduler.quota_changed
        revision = task_for_review(workflow)

        if group is not None and group.agents:
            await group.discard_failed_members()
            if revision is None:
                await group.park_members()
            else:
                await reconcile_watchdog_pool_members(workflow, group)

        if revision is None:
            await wait_for_any_event(task_changed, quota_changed)
            last_review_at = loop.time()
            continue

        if group is None:
            saved_names = list(workflow.checkpoint.watchdog_pool_agents)
            group = workflow.workgroups.ensure(
                WATCHDOGS_WORKGROUP_NAME,
                saved_member_names=saved_names,
            )

        target_size = desired_watchdog_count(workflow)
        active_watchdogs = [
            m
            for m in group.members_of_role(WatchdogAgent)
            if m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        if len(active_watchdogs) < target_size:
            if group.agents:
                await group.reactivate_members(workflow)
                active_watchdogs = [
                    m
                    for m in group.members_of_role(WatchdogAgent)
                    if m.state not in (AgentState.RETIRED, AgentState.FAILED)
                ]
            while len(active_watchdogs) < target_size and not workflow.task.should_stop:
                try:
                    spawned = await scheduler.create_agent(
                        agent_class=WatchdogAgent,
                        workgroup=group,
                        workflow=workflow,
                        workspace_id=workspace_id,
                        is_entry_agent=False,
                    )
                except AgentTransientTurnError as error:
                    logger.warning("Watchdog startup deferred after transient error: {}", error)
                    await group.discard_failed_members()
                    await asyncio.sleep(30.0)
                    break
                except BaseException as error:
                    if not isinstance(error, asyncio.CancelledError) and (
                        quota_errors := extract_quota_errors(error)
                    ):
                        for item in quota_errors:
                            if item.agent is not None:
                                await scheduler.report_quota_exhausted(item.agent)
                        await group.discard_failed_members()
                        workflow.save_checkpoint()
                        if scheduler.has_healthy_role_quota(WatchdogAgent):
                            logger.warning(
                                "Watchdog quota exhausted on startup; failing over to healthy slot: {}",
                                quota_errors[0],
                            )
                            target_size = desired_watchdog_count(workflow)
                            continue
                        if scheduler.has_healthy_quota(workflow.active_required_roles()):
                            logger.warning(
                                "Watchdog paused after model quota exhaustion while exploration continues: {}",
                                quota_errors[0],
                            )
                            await wait_for_any_event(task_changed, quota_changed)
                            last_review_at = loop.time()
                            break
                        workflow.shutting_down = True
                    raise
                saved_num = workflow.checkpoint.watchdog_pool_agents.get(spawned.agent_name, 0)
                spawned.review_number = max(spawned.review_number, saved_num)
                active_watchdogs.append(spawned)
                workflow.save_checkpoint()
            if not active_watchdogs:
                continue

        interval = revision.task_submission.agent_team.watchdog_interval_seconds
        time_budget = revision.task_submission.constraints.time_budget
        default_interval = workflow.effective_watchdog_interval_seconds(
            interval, time_budget=time_budget
        )
        effective_interval = (
            workflow.watchdog_next_interval_seconds
            if workflow.watchdog_next_interval_seconds is not None
            else default_interval
        )
        has_completed_audit = any(wd.review_number > 0 for wd in active_watchdogs)
        min_cooldown = (
            min(600.0, effective_interval / 2.0)
            if has_completed_audit
            else min(120.0, effective_interval / 3.0)
        )
        next_review_at = last_review_at + effective_interval
        now = loop.time()

        early_wake_due = workflow.watchdog_wake.is_set() and now >= last_review_at + min_cooldown
        if now < next_review_at and not early_wake_due:
            deadline = (
                min(next_review_at, last_review_at + min_cooldown)
                if workflow.watchdog_wake.is_set()
                else next_review_at
            )
            task_waiter = asyncio.create_task(task_changed.wait())
            quota_waiter = asyncio.create_task(quota_changed.wait())
            wake_waiter = (
                None
                if workflow.watchdog_wake.is_set()
                else asyncio.create_task(workflow.watchdog_wake.wait())
            )
            waiters = [w for w in (task_waiter, quota_waiter, wake_waiter) if w is not None]
            try:
                async with asyncio.timeout_at(deadline):
                    await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            except TimeoutError:
                pass
            finally:
                for waiter in waiters:
                    if not waiter.done():
                        waiter.cancel()
                await asyncio.gather(*waiters, return_exceptions=True)
            continue

        wake_reasons = workflow.consume_watchdog_wake_reasons()
        current_sig = pool_audit_signature(workflow)
        if not wake_reasons and current_sig == last_audited_sig:
            # Skip timer sweeps when no exploration node changed status or measurements,
            # unless leased experiments have run completely unchanged past a long stall horizon.
            has_leased_units = hasattr(workflow, "experiments") and any(
                entry.leased_units for entry in workflow.experiments.entries.values()
            )
            stall_horizon = max(3600.0, effective_interval * 2.0)
            if not has_leased_units or (loop.time() - last_actual_review_at) < stall_horizon:
                last_review_at = loop.time()
                continue

        workflow.watchdog_next_interval_seconds = None
        workflow.watchdog_wake_settled_target = None
        workflow.watchdog_audit_in_progress = True
        if hasattr(workflow, "exploration"):
            workflow.exploration.settled_since_watchdog = 0
        workflow.save_checkpoint()

        active_watchdogs = [
            m
            for m in group.members_of_role(WatchdogAgent)
            if m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        if not active_watchdogs:
            continue
        wave_size = 1 if len(workflow.exploration_pool.list()) < 6 else len(active_watchdogs)
        selected = active_watchdogs[:wave_size]

        async def run_member_audit(
            member: WatchdogAgent,
            shard: str | None,
            active_revision: "TaskRevision" = revision,
            reasons: tuple[str, ...] = wake_reasons,
        ) -> bool:
            return await member.review_progress(
                active_revision,
                wake_reasons=reasons,
                shard_focus=shard,
            )

        try:
            outcomes = await asyncio.gather(
                *(
                    run_member_audit(
                        wd,
                        WATCHDOG_SHARD_FOCUSES[idx % len(WATCHDOG_SHARD_FOCUSES)]
                        if len(selected) > 1
                        else None,
                    )
                    for idx, wd in enumerate(selected)
                ),
                return_exceptions=True,
            )
            for res in outcomes:
                if isinstance(res, BaseException):
                    raise res
        except AgentTransientTurnError as error:
            logger.warning(
                "Watchdog review interrupted by transient error; retrying in 60s on existing session: {}",
                error,
            )
            await group.discard_failed_members()
            for reason in wake_reasons:
                workflow.request_watchdog_review(reason)
            last_review_at = loop.time() - effective_interval + 60.0
            continue
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError) and (
                quota_errors := extract_quota_errors(error)
            ):
                for item in quota_errors:
                    if item.agent is not None:
                        await scheduler.report_quota_exhausted(item.agent)
                await group.close_members()
                workflow.save_checkpoint()
                if scheduler.has_healthy_role_quota(WatchdogAgent):
                    logger.warning(
                        "Watchdog quota exhausted during review; failing over to healthy slot: {}",
                        quota_errors[0],
                    )
                    continue
                if scheduler.has_healthy_quota(workflow.active_required_roles()):
                    logger.warning(
                        "Watchdog paused after model quota exhaustion while exploration continues: {}",
                        quota_errors[0],
                    )
                    await wait_for_any_event(task_changed, quota_changed)
                    last_review_at = loop.time()
                    continue
                workflow.shutting_down = True
            raise

        workflow.watchdog_audit_in_progress = False
        last_audited_sig = pool_audit_signature(workflow)
        workflow.save_checkpoint()
        for wd, ok in zip(selected, outcomes, strict=False):
            if not ok:
                logger.warning(
                    "{} did not submit a report for task revision {}.",
                    wd.agent_name,
                    revision.revision_number,
                )
        last_review_at = loop.time()
        last_actual_review_at = last_review_at


def pool_audit_signature(workflow: "DefaultWorkflow") -> tuple[tuple[object, ...], ...]:
    """Capture node statuses and measurement counts so Watchdog's own report refresh does not self-wake."""
    return tuple(
        (
            item.exploration_id,
            item.status,
            len(item.measurements),
            item.cleanup_pending,
        )
        for item in workflow.exploration_pool.list()
    )


def desired_watchdog_count(workflow: "DefaultWorkflow") -> int:
    """Return active Watchdog pool size (`1..3`) bounded by configured `Watchdog` role quota."""
    quota = workflow.agent_scheduler.max_concurrent_role(WatchdogAgent)
    if quota == "unlimited":
        return len(WATCHDOG_SHARD_FOCUSES)
    return max(0, min(int(quota), len(WATCHDOG_SHARD_FOCUSES)))


async def reconcile_watchdog_pool_members(
    workflow: "DefaultWorkflow",
    group: "Workgroup",
) -> None:
    """Retire over-quota or model-exhausted `Watchdog` members cleanly between audit waves."""
    scheduler = workflow.agent_scheduler
    target = desired_watchdog_count(workflow)
    while True:
        live = [
            m
            for m in group.members_of_role(WatchdogAgent)
            if m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        if not live:
            return
        victim = scheduler.select_agent_to_retire(live, capacity=target)
        if victim is None:
            return
        cfg = victim.agent_runtime.agent_config
        if (
            victim.state == AgentState.FAILED
            or (canonical_harness_name(cfg.harness), cfg.model) in scheduler.exhausted_models
        ):
            await group.discard_member(victim)
        else:
            await victim.park_in_place()
        workflow.save_checkpoint()


def task_for_review(workflow: "DefaultWorkflow") -> "TaskRevision | None":
    """Return `workflow.task.current_task` when `Watchdog` is declared with nonzero quota, else `None`."""
    revision = workflow.task.current_task
    if (
        revision is not None
        and workflow.effective_team_roles(revision.task_submission.agent_team.roles).get(
            WatchdogAgent.role_name
        )
        and workflow.agent_scheduler.max_concurrent_role(WatchdogAgent) != 0
    ):
        return revision
    return None


async def wait_for_any_event(*events: asyncio.Event) -> None:
    """Block until at least one `asyncio.Event` in `events` fires."""
    tasks = [asyncio.create_task(ev.wait()) for ev in events]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for pending in tasks:
            if not pending.done():
                pending.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
