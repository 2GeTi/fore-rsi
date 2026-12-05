# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Periodic Watchdog supervision loop for the built-in `default` workflow.

Maintains at most one resident `WatchdogAgent` in the dedicated `watchdog` workgroup,
scheduling progress reviews every `watchdog_interval_seconds` and retiring or replacing
the session cleanly at review boundaries when task revisions alter role allocations.
"""

import asyncio
from typing import TYPE_CHECKING

from loguru import logger

from forersi.workflow_runtimes.base_agent import (
    AgentTransientTurnError,
    extract_quota_errors,
)

from ..agents.watchdog.agent import WatchdogAgent

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..workflow import DefaultWorkflow


async def run_watchdog_subflow(workflow: "DefaultWorkflow", workspace_id: str) -> None:
    """Keep one resident `WatchdogAgent` running scheduled reviews while its role is enabled.

    Supervised as a background task by `DefaultWorkflow.run_workflow`.

    Scheduling and review flow:
        [Watchdog enabled] --> start/reactivate zero-context `watchdog` workgroup
            --> wait until `last_review_at + interval` (or early anomaly wake)
            +-- review due       --> `watchdog.review_progress(revision)` --> reset `last_review_at`
            +-- task updated     --> keep session & schedule if still eligible; else park dormant at boundary
            +-- role disabled    --> park `watchdog` members (`RETIRED`, pane kept open) --> wait on `workflow.task.changed`

        [inside `review_progress`] --> inspect transcripts & pool --> write Markdown report
            --> optionally message teammates --> publish report path via `submit_watchdog_report`
    """
    scheduler = workflow.agent_scheduler
    loop = asyncio.get_running_loop()
    last_review_at = loop.time()
    endgame_reviewed_key: tuple[int, int] | None = None
    group = None
    while not workflow.task.submissions_closed and not workflow.task.should_stop:
        # Stage 1: Re-evaluate role eligibility at startup, after wakeups, and after each review.
        task_changed = workflow.task.changed
        revision = task_for_review(workflow)
        if group is not None and group.agents:
            await group.discard_failed_members()
            if revision is None:
                await group.park_members()
            elif group.has_active_members((WatchdogAgent,)) and not scheduler.can_reuse_workgroup(group):
                await group.close_members()
                continue
        if revision is None:
            await task_changed.wait()
            last_review_at = loop.time()
            continue

        # Stage 2: Ensure the `watchdog` workgroup has a live active `WatchdogAgent` session.
        if group is None:
            saved_wd = workflow.checkpoint.watchdog
            saved_names = (
                {WatchdogAgent.role_name: saved_wd[1]} if saved_wd is not None else None
            )
            group = workflow.workgroups.workgroups_by_name.get("watchdog")
            if group is None:
                group = await workflow.workgroups.create(
                    workspace_id=workspace_id,
                    workgroup_name="watchdog",
                    saved_agent_names=saved_names,
                )
            elif saved_names and not group.saved_agent_names:
                group.saved_agent_names.update(saved_names)
        if group.agents and not group.has_active_members((WatchdogAgent,)):
            await group.reactivate_members(workflow)
        if not group.has_active_members((WatchdogAgent,)):
            try:
                await group.start_members(workflow, (WatchdogAgent,), workspace_id=workspace_id)
            except AgentTransientTurnError as error:
                logger.warning("Watchdog startup deferred after transient error: {}", error)
                await group.discard_failed_members()
                last_review_at = loop.time()
                continue
            except BaseException as error:
                if not isinstance(error, asyncio.CancelledError) and (
                    quota_errors := extract_quota_errors(error)
                ):
                    for item in quota_errors:
                        if item.agent is not None:
                            await scheduler.report_quota_exhausted(item.agent)
                    group.saved_agent_names.pop(WatchdogAgent.role_name, None)
                    await group.close_members()
                    workflow.save_checkpoint()
                    if scheduler.has_healthy_role_quota(WatchdogAgent):
                        logger.warning(
                            "Watchdog quota exhausted on startup; failing over to remaining healthy model slot: {}",
                            quota_errors[0],
                        )
                        continue
                    if scheduler.has_healthy_quota(workflow.exploration_roles):
                        logger.warning(
                            "Watchdog paused after model quota exhaustion while exploration team continues: {}",
                            quota_errors[0],
                        )
                        await task_changed.wait()
                        last_review_at = loop.time()
                        continue
                    workflow.shutting_down = True
                raise
            watchdog = group.member(WatchdogAgent)
            if workflow.checkpoint.watchdog is not None:
                watchdog.review_number = max(
                    watchdog.review_number, workflow.checkpoint.watchdog[2]
                )
            workflow.save_checkpoint()
            continue

        # Stage 3: Wait until the next scheduled review timestamp—or wake early once a minimum
        # cooldown elapses when subflows signal repeated anomalies (e.g. cold-group churn or
        # consecutive experiment failures). Do not reset `last_review_at` on intermediate task edits.
        interval = revision.task_submission.agent_team.watchdog_interval_seconds
        assert interval is not None  # Enforced by `submit_task` whenever Watchdog has nonzero quota.
        min_cooldown = min(600.0, interval / 3.0)
        next_review_at = last_review_at + interval
        now = loop.time()
        endgame_trigger = False
        time_budget = revision.task_submission.constraints.time_budget
        current_endgame_key = (
            (revision.revision_number, round(time_budget))
            if time_budget is not None
            else None
        )
        if current_endgame_key is not None and endgame_reviewed_key != current_endgame_key:
            delay_to_endgame, endgame_lead = endgame_review_delay_seconds(workflow, revision)
            endgame_at = max(last_review_at + min_cooldown, now + delay_to_endgame)
            if endgame_at + 60.0 < next_review_at:
                next_review_at = endgame_at
                endgame_trigger = True

        early_wake_due = workflow.watchdog_wake.is_set() and now >= last_review_at + min_cooldown
        if now < next_review_at and not early_wake_due:
            deadline = (
                min(next_review_at, last_review_at + min_cooldown)
                if workflow.watchdog_wake.is_set()
                else next_review_at
            )
            task_waiter = asyncio.create_task(task_changed.wait())
            wake_waiter = (
                None
                if workflow.watchdog_wake.is_set()
                else asyncio.create_task(workflow.watchdog_wake.wait())
            )
            waiters = [w for w in (task_waiter, wake_waiter) if w is not None]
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

        # Stage 4: Run one scheduled, endgame-convergence, or anomaly-triggered review turn.
        watchdog = group.member(WatchdogAgent)
        wake_reasons = list(workflow.consume_watchdog_wake_reasons())
        if endgame_trigger and current_endgame_key is not None:
            endgame_reviewed_key = current_endgame_key
            wake_reasons.append(
                f"Endgame convergence window reached (~{round(endgame_lead)}s before time_budget): "
                "prioritize synthesizing compatible mature frontier branches and halt speculative "
                "new fan-out that cannot complete full validation before the deadline."
            )
        try:
            ok = await watchdog.review_progress(revision, wake_reasons=tuple(wake_reasons))
        except AgentTransientTurnError as error:
            logger.warning("Watchdog review interrupted by transient error: {}", error)
            await group.discard_failed_members()
            last_review_at = loop.time()
            continue
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError) and (
                quota_errors := extract_quota_errors(error)
            ):
                for item in quota_errors:
                    if item.agent is not None:
                        await scheduler.report_quota_exhausted(item.agent)
                group.saved_agent_names.pop(WatchdogAgent.role_name, None)
                await group.close_members()
                workflow.save_checkpoint()
                if scheduler.has_healthy_role_quota(WatchdogAgent):
                    logger.warning(
                        "Watchdog quota exhausted during review; failing over to remaining healthy model slot: {}",
                        quota_errors[0],
                    )
                    continue
                if scheduler.has_healthy_quota(workflow.exploration_roles):
                    logger.warning(
                        "Watchdog paused after model quota exhaustion while exploration team continues: {}",
                        quota_errors[0],
                    )
                    await task_changed.wait()
                    last_review_at = loop.time()
                    continue
                workflow.shutting_down = True
            raise
        workflow.save_checkpoint()
        if ok:
            await watchdog.reset_conversation_if_bloated()
        else:
            logger.warning(
                "{} did not submit a report for task revision {}.",
                watchdog.agent_name,
                revision.revision_number,
            )
        last_review_at = loop.time()


def endgame_review_delay_seconds(
    workflow: "DefaultWorkflow",
    revision: "TaskRevision",
) -> tuple[float, float]:
    """Return `(delay_seconds_from_now, endgame_lead_seconds)` for the endgame synthesis review window."""
    time_budget = revision.task_submission.constraints.time_budget
    assert time_budget is not None
    median_eval = workflow.median_valid_eval_seconds() or 0
    lead = min(
        time_budget * 0.45,
        max(min(1800.0, time_budget * 0.25), median_eval * 1.6),
    )
    target_elapsed = max(0.0, time_budget - lead)
    delay = max(0.0, target_elapsed - workflow.task.elapsed_seconds)
    return delay, lead


def task_for_review(workflow: "DefaultWorkflow") -> "TaskRevision | None":
    """Return `workflow.task.current_task` when `Watchdog` is declared with a nonzero quota, else `None`."""
    revision = workflow.task.current_task
    if (
        revision is not None
        and revision.task_submission.agent_team.roles.get(WatchdogAgent.role_name)
        and workflow.agent_scheduler.max_concurrent_workgroups((WatchdogAgent,)) != 0
    ):
        return revision
    return None
