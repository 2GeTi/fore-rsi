# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner post-`BLIND_CHECK` `mature` deliverable promotion hook runner and fault broadcaster.

Owns background vs synchronous execution, FIFO lock serialization, `.workflow-switch` overlay
dispatch with `<1ms` fault rollback, causal hard timeouts, process-tree reaping, atomic hook log
persistence (`<session>/runtime/hooks/on_mature_promoted-<id>.log`), and Screen-1 alerts:

    BLIND_CHECK commits status='mature' in lineage.sqlite3
        --> MaturePromotionHookRunner.schedule_or_await(item, prior_status=..., wait=...)
            +-- [mid-run: wait=False] --> spawn FIFO-serialized background Task (<1ms return)
            +-- [finish:  wait=True]  --> await FIFO queue + hook completion before Task.record_stop
            +-> invoke_overlay_or_workflow_hook(item)
                --> TaskDefaultWorkflow.on_mature_promoted(item)
                    --> execute_default_mature_promotion_hook(workflow, item)
                        --> python shared/on_mature_promoted.py (--session-dir, --exploration-id, --workspace)
                        --> write runtime/hooks/on_mature_promoted-<id>.log + non-rollback Screen-1 alerts
"""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree
from forersi.workflow_runtimes._run_settlement import drain_tasks_uncancelled

from .overlay import OVERLAY_HOOK_RUNTIME_ERRORS

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

    from .workflow import TaskDefaultWorkflow

__all__ = [
    "DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS",
    "HOOKS_DIR_NAME",
    "MATURE_PROMOTION_HOOK_FILENAME",
    "MATURE_PROMOTION_HOOK_TIMEOUT_ENV_VAR",
    "MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS",
    "MaturePromotionHookRunner",
    "execute_default_mature_promotion_hook",
    "publish_runtime_hook_alert",
]

HOOKS_DIR_NAME = "hooks"
MATURE_PROMOTION_HOOK_FILENAME = "on_mature_promoted.py"
MATURE_PROMOTION_HOOK_TIMEOUT_ENV_VAR = "FRSI_MATURE_HOOK_TIMEOUT_SECONDS"
# Post-promotion hooks such as `shared/on_mature_promoted.py` may wait up to ~10 min
# (`--slot-wait-seconds 600`) for a contended evaluation slot and then execute a clean-room full
# multi-benchmark rebuild + global deliverable commit (~15-20 min), so the default hard timeout is
# 30 min (1800s) and scales up to 45 min (2700s) for long full-evaluation nodes.
DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS = 1800.0
MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS = 2700.0


class MaturePromotionHookRunner:
    """Single owner of FIFO-serialized background and synchronous `on_mature_promoted` executions."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.execution_lock = asyncio.Lock()
        self.in_flight_tasks: dict[str, asyncio.Task[Path | None]] = {}

    async def schedule_or_await(
        self,
        item: ExplorationItem,
        *,
        prior_status: str,
        wait: bool,
    ) -> Path | None:
        """Schedule `on_mature_promoted` in the background on mid-run promotions, or await synchronously on `finish`.

        Serializes executions across `self.execution_lock` in exact `BLIND_CHECK` approval order so
        an earlier slow clean-room rebuild never overwrites a newer promoted node's global
        deliverable, while `wait=True` drains queued and active promotion hooks before
        `Task.record_stop` latches session completion. Pure `adopted_conditions=[]` stepping stones
        skip global deliverable export whenever the pool already contains a condition-adopting
        `mature` leader.
        """
        eid = (item.exploration_id or "").strip()
        eligible = (
            bool(eid)
            and prior_status != "mature"
            and item.status == "mature"
            and item.reused_from is None
            and not self._is_suppressed_stepping_stone(item)
        )
        if not eligible:
            if wait:
                await self.drain()
            return None

        if existing := self.in_flight_tasks.get(eid):
            return await existing if wait else None

        if not self._has_configured_hook(eid):
            if wait:
                await self.drain()
            return None

        async def execute_serialized() -> Path | None:
            try:
                async with self.execution_lock:
                    return await self.invoke_overlay_or_workflow_hook(item)
            finally:
                self.in_flight_tasks.pop(eid, None)

        hook_task = asyncio.create_task(
            execute_serialized(),
            name=f"on-mature-promoted-{eid}",
        )
        self.in_flight_tasks[eid] = hook_task
        if wait:
            return await hook_task
        return None

    async def execute_confirmed_closeout_hook(
        self,
        item: ExplorationItem,
    ) -> Path | None:
        """Execute `on_mature_promoted` synchronously after `VERIFY_CLOSEOUT` approval (safe across `forersi resume`)."""
        eid = (item.exploration_id or "").strip()
        if (
            not eid
            or item.status != "mature"
            or item.reused_from is not None
            or self._is_suppressed_stepping_stone(item)
        ):
            await self.drain()
            return None

        if existing := self.in_flight_tasks.get(eid):
            return await existing

        if not self._has_configured_hook(eid):
            await self.drain()
            return None

        await self.drain()
        async with self.execution_lock:
            return await self.invoke_overlay_or_workflow_hook(item)

    async def drain(self, *, force_cancel: bool = False) -> None:
        """Wait for background `on_mature_promoted` hooks on session exit, or reap subprocess trees on abort."""
        pending = [task for task in self.in_flight_tasks.values() if not task.done()]
        if not pending:
            return
        abort_hooks = (
            force_cancel
            or self.workflow.stop_requested.is_set()
            or self.workflow.is_operator_host_stopping()
            or (self.workflow.shutting_down and not self.workflow._run_settlement.is_completed)
        )
        if abort_hooks:
            if await drain_tasks_uncancelled(pending, cancel=True):
                raise asyncio.CancelledError()
            return

        gather_task = asyncio.ensure_future(asyncio.gather(*pending, return_exceptions=True))
        stop_task = asyncio.create_task(self.workflow.stop_requested.wait())
        try:
            done, _ = await asyncio.wait(
                {gather_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done and not gather_task.done():
                for task_handle in pending:
                    if not task_handle.done():
                        task_handle.cancel()
                await gather_task
        finally:
            stop_task.cancel()
            await asyncio.gather(stop_task, return_exceptions=True)

    # ------------------------------------------------------------------
    # Read-only script, log path, and causal timeout queries
    # ------------------------------------------------------------------

    def script_path(self) -> Path:
        """Return `<session>/shared/on_mature_promoted.py`."""
        filename = getattr(
            self.workflow,
            "MATURE_PROMOTION_HOOK_FILENAME",
            MATURE_PROMOTION_HOOK_FILENAME,
        )
        return (self.workflow.shared_directory / filename).resolve()

    def _is_suppressed_stepping_stone(self, item: ExplorationItem) -> bool:
        """Return True when `item` adopts zero conditions in a pool that already has a condition-adopting `mature` leader."""
        if item.adopted_conditions:
            return False
        return any(
            other.status == "mature" and bool(other.adopted_conditions)
            for other in self.workflow.exploration_pool.list()
        )

    def _has_configured_hook(self, exploration_id: str) -> bool:
        """Return True when `<session>/shared/on_mature_promoted.py` or a custom subclass/overlay hook exists."""
        from .workflow import TaskDefaultWorkflow

        overlay = self.workflow.dispatch_overlay(self.workflow.overlay_for_node(exploration_id))
        has_custom_override = type(
            self.workflow
        ).on_mature_promoted is not TaskDefaultWorkflow.on_mature_promoted or (
            overlay is not None
            and getattr(overlay.workflow_cls, "on_mature_promoted", None)
            not in (
                None,
                TaskDefaultWorkflow.on_mature_promoted,
                type(self.workflow).on_mature_promoted,
            )
        )
        return has_custom_override or self.script_path().is_file()

    def log_path(self, exploration_id: str) -> Path:
        """Return `<session>/runtime/hooks/on_mature_promoted-<id>.log`."""
        return (
            self.workflow.runtime_directory
            / HOOKS_DIR_NAME
            / f"on_mature_promoted-{exploration_id.strip()}.log"
        ).resolve()

    def timeout_seconds(self, item: ExplorationItem) -> float:
        """Return the causal hard timeout (in seconds) for `on_mature_promoted` on `item`.

        Respects `FRSI_MATURE_HOOK_TIMEOUT_SECONDS` when set; otherwise budgets `600s` for shared
        evaluation-slot acquisition (`--slot-wait-seconds 600`) plus `1.5x` the node's own measured
        or estimated evaluation runtime for clean-room full rebuild and global artifact verification,
        bounded between `mature_promotion_hook_default_timeout_seconds` (1800s = 30 min) and
        `mature_promotion_hook_max_timeout_seconds` (2700s = 45 min).
        """
        raw_env = os.environ.get(MATURE_PROMOTION_HOOK_TIMEOUT_ENV_VAR, "").strip()
        if raw_env:
            with suppress(ValueError):
                parsed = float(raw_env)
                if math.isfinite(parsed) and parsed >= 1.0:
                    return parsed
        default_floor = float(
            getattr(
                self.workflow,
                "mature_promotion_hook_default_timeout_seconds",
                DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS,
            )
        )
        max_ceiling = float(
            getattr(
                self.workflow,
                "mature_promotion_hook_max_timeout_seconds",
                MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS,
            )
        )
        measured_eval_seconds = max(
            float(item.total_experiment_seconds()),
            float(item.estimated_seconds or 0),
        )
        return min(max_ceiling, max(default_floor, 600.0 + 1.5 * measured_eval_seconds))

    # ------------------------------------------------------------------
    # Overlay-aware hook dispatch with `<1ms` fault rollback
    # ------------------------------------------------------------------

    async def invoke_overlay_or_workflow_hook(self, item: ExplorationItem) -> Path | None:
        """Dispatch `on_mature_promoted` across node overlays or `workflow` without rolling back `mature`."""
        from .workflow import TaskDefaultWorkflow

        eid = (item.exploration_id or "").strip()
        target = self.workflow.dispatch_overlay(self.workflow.overlay_for_node(eid))
        if target is not None:
            candidate_fn = getattr(target.workflow_cls, "on_mature_promoted", None)
            root_fn = getattr(type(self.workflow), "on_mature_promoted", None)
            base_fn = getattr(TaskDefaultWorkflow, "on_mature_promoted", None)
            if (
                callable(candidate_fn)
                and candidate_fn is not root_fn
                and candidate_fn is not base_fn
            ):
                try:
                    raw = candidate_fn(target.delegate, item)
                    resolved = await raw if inspect.isawaitable(raw) else raw
                    return resolved if isinstance(resolved, Path) else None
                except (*OVERLAY_HOOK_RUNTIME_ERRORS, ValueError) as error:
                    self.workflow.rollback_overlay(target, "on_mature_promoted", error)

        try:
            return await self.workflow.on_mature_promoted(item)
        except (*OVERLAY_HOOK_RUNTIME_ERRORS, ValueError) as error:
            alert = f"on_mature_promoted hook raised {type(error).__name__} on #{eid}: {error}"
            logger.warning("{}", alert)
            publish_runtime_hook_alert(self.workflow, alert)
            return None


async def execute_default_mature_promotion_hook(
    workflow: TaskDefaultWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Execute `<session>/shared/on_mature_promoted.py` idempotently with bounded timeout and process-tree cleanup."""
    eid = (item.exploration_id or "").strip()
    if not eid:
        return None
    runner = workflow.promotion_hooks
    script_path = runner.script_path()
    if not script_path.is_file():
        return None
    log_path = runner.log_path(eid)
    if log_path.is_file():
        return log_path

    session_dir_str = str(workflow.session_directory.resolve())
    workspace_str = (
        str(Path(item.code_workspace_path).resolve()) if item.code_workspace_path else ""
    )
    timeout_seconds = runner.timeout_seconds(item)
    argv = [
        sys.executable,
        str(script_path),
        "--session-dir",
        session_dir_str,
        "--exploration-id",
        eid,
        "--workspace",
        workspace_str,
    ]
    hook_env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE", "1"),
        "FRSI_SESSION_DIR": session_dir_str,
        "FRSI_EXPLORATION_ID": eid,
        "FRSI_WORKSPACE": workspace_str,
        "FRSI_ADOPTED_CONDITIONS": ",".join(item.adopted_conditions),
    }

    timed_out = False
    exit_code: int | None = None
    output_text = ""
    launch_error = ""
    proc: asyncio.subprocess.Process | None = None

    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=session_dir_str,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=hook_env,
            start_new_session=(sys.platform != "win32"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        try:
            async with asyncio.timeout(timeout_seconds):
                raw_out, _ = await proc.communicate()
            output_text = raw_out.decode("utf-8", errors="replace")
            exit_code = proc.returncode
        except TimeoutError:
            timed_out = True
            await terminate_process_tree(proc, timeout=1.0)
            if proc.stdout is not None:
                with suppress(OSError, RuntimeError, TimeoutError):
                    async with asyncio.timeout(0.5):
                        partial = await proc.stdout.read()
                    output_text = partial.decode("utf-8", errors="replace")
            exit_code = proc.returncode
    except asyncio.CancelledError:
        if proc is not None:
            await terminate_process_tree(proc, timeout=1.0)
            exit_code = proc.returncode
        cancel_lines = [
            f"exploration_id: {eid}",
            f"script_path: {script_path}",
            f"session_dir: {session_dir_str}",
            f"workspace: {workspace_str}",
            f"timeout_seconds: {timeout_seconds}",
            "cancelled: True",
            f"exit_code: {exit_code}",
            "--- output ---",
            output_text.rstrip(),
        ]
        write_private_text(log_path, "\n".join(cancel_lines).rstrip() + "\n")
        raise
    except OSError as error:
        launch_error = str(error)

    log_lines = [
        f"exploration_id: {eid}",
        f"script_path: {script_path}",
        f"session_dir: {session_dir_str}",
        f"workspace: {workspace_str}",
        f"timeout_seconds: {timeout_seconds}",
        f"timed_out: {timed_out}",
        f"exit_code: {exit_code}",
    ]
    if launch_error:
        log_lines.append(f"launch_error: {launch_error}")
    log_lines.append("--- output ---")
    log_lines.append(output_text.rstrip())
    write_private_text(log_path, "\n".join(log_lines).rstrip() + "\n")

    if launch_error or timed_out or exit_code != 0:
        failure_reason = (
            f"launch_error={launch_error}"
            if launch_error
            else (
                f"timed_out after {timeout_seconds:.0f}s" if timed_out else f"exit_code={exit_code}"
            )
        )
        alert = (
            f"Post-promotion hook `{script_path.name}` failed on mature node #{eid} "
            f"({failure_reason}; log: `{log_path}`)."
        )
        logger.warning("{}", alert)
        publish_runtime_hook_alert(workflow, alert)
    return log_path


def publish_runtime_hook_alert(workflow: TaskDefaultWorkflow, message: str) -> None:
    """Wake `Watchdog` (`Trigger signals`) and post a Screen-1 `Workflow notices` / inbox alert."""
    cleaned = message.strip()
    if not cleaned:
        return
    workflow.request_watchdog_review(cleaned, urgent=True)
    workflow.shared_docs.append_message(
        sender="workflow",
        scope="global",
        audience="global",
        message=cleaned,
    )
    delivered_experimenter = False
    for member in (
        *workflow.agent_scheduler.active_agents,
        *workflow.agent_scheduler.dormant_agents,
    ):
        if member.role_name in ("Experimenter", "Watchdog"):
            member.add_to_inbox(cleaned, sender="workflow")
            if member.role_name == "Experimenter":
                delivered_experimenter = True
    if delivered_experimenter:
        workflow.experiments.notify_queue()
