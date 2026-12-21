# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner hardware experiment lease process teardown and interrupted-lease release.

Owns local process-tree termination (`psutil` descendants, POSIX process-group signals, Windows
`taskkill /T /F`), bounded remote/cloud `cleanup_command` execution with atomic log capture
(`<session>/runtime/hooks/lease_cleanup-<id>.log`), unit-collision protection on failed remote
teardown, Watchdog kick/invalidation lease reclamation, and `Experimenter.release_interrupted_lease`:

    kick_and_respawn / repair_pool(invalidate) / quota_failover / return_queued_experiment
        --> teardown_experiment_lease(table, exploration_id, ...)
            --> terminate_local_pid_tree(lease.pid) + run_lease_cleanup_command(lease.cleanup_command)
                +-- [PID dead & cleanup exit 0] --> free units from active_leases, update pool & wake
                +-- [cleanup failed / timeout]  --> retain lease as interrupted=True with
                                                    last_cleanup_status & alert Watchdog/Experimenter
                    --> Experimenter verifies host --> verify_and_release_interrupted_lease(...)
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import psutil

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree

from .promotion_hooks import HOOKS_DIR_NAME, publish_runtime_hook_alert

if TYPE_CHECKING:
    from .checkpoint import EvaluationMode
    from .experimenter_driver import ExperimentLeaseTable

type InterruptedLeaseDisposition = Literal["requeue", "bounce", "retire"]

__all__ = [
    "LEASE_CLEANUP_TIMEOUT_SECONDS",
    "InterruptedLeaseDisposition",
    "is_pid_alive",
    "lease_cleanup_log_path",
    "run_lease_cleanup_command",
    "teardown_experiment_lease",
    "teardown_invalidated_node_lease",
    "teardown_kicked_explorer_slot_lease",
    "teardown_owner_experiment_leases",
    "terminate_local_pid_tree",
    "verify_and_release_interrupted_lease",
]

# Covers a WAN SSH connection handshake + remote PGID signal or cloud session stop CLI call
# without allowing a hung network endpoint to stall Watchdog kick_and_respawn or pool repair.
LEASE_CLEANUP_TIMEOUT_SECONDS = 20.0


# ------------------------------------------------------------------
# Primary lease teardown and Experimenter interrupted-lease release entry points
# ------------------------------------------------------------------


async def teardown_experiment_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    reason: str,
    requeue: bool = False,
    deferred: bool = False,
    retire_reason: str | None = None,
    bounce_reason: str | None = None,
) -> tuple[bool, str]:
    """Reap local process tree, execute registered `cleanup_command`, and reconcile hardware units."""
    workflow = table.workflow
    eid = exploration_id.strip()
    lease = table.active_leases.get(eid)
    local_dead = True
    cmd_ok = True
    status_summary = "no_active_lease"

    if lease is not None:
        local_dead = await terminate_local_pid_tree(lease.pid)
        if lease.cleanup_command:
            cmd_ok, status_summary, _ = await run_lease_cleanup_command(
                workflow.session_directory,
                workflow.runtime_directory,
                eid,
                lease.cleanup_command,
                reason=reason,
            )
        else:
            status_summary = (
                "local_pid_terminated" if lease.pid is not None else "no_tracked_process"
            )

    if eid in table.fifo_queue:
        table.fifo_queue.remove(eid)

    if retire_reason is not None:
        table.queued_modes.pop(eid, None)
        with suppress(FileNotFoundError):
            workflow.exploration_pool.update(
                eid,
                status="retired",
                branch_stop_reason=retire_reason,
            )
        if ev := table.item_events.get(eid):
            ev.set()
    elif bounce_reason is not None:
        table.queued_modes.pop(eid, None)
        with suppress(FileNotFoundError):
            workflow.exploration_pool.update(
                eid,
                status="exploring",
                experiment_summary=bounce_reason,
            )
        if ev := table.item_events.get(eid):
            ev.set()

    if lease is None or (local_dead and cmd_ok):
        had_lease = table.active_leases.pop(eid, None) is not None
        if had_lease:
            table.deferred_until_queue_change.clear()
        if deferred:
            table.deferred_until_queue_change.add(eid)
        if requeue and retire_reason is None and bounce_reason is None:
            with suppress(FileNotFoundError):
                item = workflow.exploration_pool.get(eid)
                if item.status == "experimenting":
                    workflow.exploration_pool.update(eid, status="queued_for_experiment")
                if item.status in ("queued_for_experiment", "experimenting") and (
                    eid not in table.fifo_queue
                ):
                    table.fifo_queue.append(eid)
        workflow.save_checkpoint()
        table.notify_queue()
        return True, status_summary

    failure_detail = f"cleanup_incomplete ({reason}): local_pid_dead={local_dead}, {status_summary}"
    lease.interrupted = True
    lease.last_cleanup_status = failure_detail
    lease.due_at_monotonic = 0.0
    workflow.save_checkpoint()
    alert = (
        f"Experiment lease #{eid} (units={list(lease.units)}) retained as interrupted after "
        f"incomplete cleanup: {failure_detail}"
    )
    publish_runtime_hook_alert(workflow, alert)
    table.notify_queue()
    return False, failure_detail


async def teardown_owner_experiment_leases(
    table: ExperimentLeaseTable,
    owner_name: str,
    *,
    reason: str,
    requeue: bool = True,
) -> list[tuple[str, bool, str]]:
    """Run bounded teardown across every active hardware lease owned by `owner_name`."""
    owned_eids = [
        eid for eid, lease in list(table.active_leases.items()) if lease.owner == owner_name
    ]
    results: list[tuple[str, bool, str]] = []
    for eid in owned_eids:
        ok, summary = await teardown_experiment_lease(table, eid, reason=reason, requeue=requeue)
        results.append((eid, ok, summary))
    return results


async def teardown_kicked_explorer_slot_lease(
    table: ExperimentLeaseTable,
    *,
    active_item_id: str | None,
    explorer_member_name: str,
    kick_reason: str,
) -> None:
    """Tear down any queued or running experiment lease held by an `ExplorerSlot` being kicked."""
    if not active_item_id or active_item_id == BASELINE_ID:
        return
    with suppress(FileNotFoundError):
        item = table.workflow.exploration_pool.get(active_item_id)
        if (
            active_item_id in table.active_leases
            or active_item_id in table.fifo_queue
            or item.status in ("queued_for_experiment", "experimenting")
        ):
            await teardown_experiment_lease(
                table,
                active_item_id,
                reason=f"Watchdog kick on {explorer_member_name}: {kick_reason}",
                retire_reason=f"Watchdog circuit-breaker respawn: {kick_reason}",
            )


async def teardown_invalidated_node_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    invalidation_reason: str,
) -> None:
    """Tear down any queued or running experiment lease before Watchdog invalidates `exploration_id`."""
    eid = exploration_id.strip().lstrip("#")
    if not eid or eid == BASELINE_ID:
        return
    with suppress(FileNotFoundError):
        item = table.workflow.exploration_pool.get(eid)
        if (
            eid in table.active_leases
            or eid in table.fifo_queue
            or item.status in ("queued_for_experiment", "experimenting")
        ):
            await teardown_experiment_lease(
                table,
                eid,
                reason=f"Watchdog invalidated node #{eid}: {invalidation_reason}",
                bounce_reason=(
                    f"Invalidated by Watchdog: {invalidation_reason}"
                    if item.status in ("queued_for_experiment", "experimenting")
                    else None
                ),
            )


async def verify_and_release_interrupted_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    experimenter_name: str,
    verification_note: str,
    disposition: InterruptedLeaseDisposition = "requeue",
    run_cleanup_command: bool = True,
) -> dict[str, object]:
    """Verify local/remote process termination and release an interrupted hardware lease directly.

    Raises `ValueError` (converted to `ToolError` by `ExperimenterAgent.release_interrupted_lease`)
    whenever `verification_note` is empty, `#0` is asked to retire, `cleanup_command` fails while
    `run_cleanup_command=True`, or `lease.pid` remains alive locally.
    """
    workflow = table.workflow
    eid = exploration_id.strip()
    cleaned_note = verification_note.strip()
    if not cleaned_note:
        raise ValueError(
            "`verification_note` must state how you verified process and device cleanup."
        )
    if eid == BASELINE_ID and disposition == "retire":
        raise ValueError(
            "Baseline `#0` cannot be retired; use `disposition='requeue'` or `'bounce'`."
        )

    lease = table.active_leases.get(eid)
    freed_units: list[str] = list(lease.units) if lease is not None else []
    eval_mode: EvaluationMode = lease.evaluation_mode if lease is not None else "full"
    cleanup_status = "verified_by_experimenter"

    if lease is not None:
        if run_cleanup_command and lease.cleanup_command:
            cmd_ok, cmd_status, _ = await run_lease_cleanup_command(
                workflow.session_directory,
                workflow.runtime_directory,
                eid,
                lease.cleanup_command,
                reason=f"Experimenter release_interrupted_lease ({experimenter_name}): {cleaned_note}",
            )
            cleanup_status = cmd_status
            if not cmd_ok:
                lease.interrupted = True
                lease.last_cleanup_status = cmd_status
                workflow.save_checkpoint()
                raise ValueError(
                    f"Registered `cleanup_command` did not exit 0 ({cmd_status}). "
                    "Inspect the target host/session directly; once the remote process is "
                    "confirmed exited and units are clean, call `release_interrupted_lease` "
                    "with `run_cleanup_command=False` and record the verification evidence."
                )
        if lease.pid is not None and is_pid_alive(lease.pid):
            local_dead = await terminate_local_pid_tree(lease.pid)
            if not local_dead:
                raise ValueError(
                    f"Local PID {lease.pid} for `#{eid}` is still alive; terminate it before "
                    f"releasing leased units {freed_units}."
                )
        table.active_leases.pop(eid, None)
        table.deferred_until_queue_change.clear()

    with suppress(FileNotFoundError):
        item = workflow.exploration_pool.get(eid)
        if item.status in ("experimenting", "queued_for_experiment"):
            if disposition == "requeue":
                workflow.exploration_pool.update(eid, status="queued_for_experiment")
                table.enqueue_experiment(eid, evaluation_mode=eval_mode)
            elif disposition == "retire":
                table.return_queued_item(eid, reason=cleaned_note, retire=True)
            else:
                table.return_queued_item(eid, reason=cleaned_note, retire=False)

    workflow.save_checkpoint()
    workflow.explorers.wake_all()
    table.notify_queue()
    return {
        "released_exploration_id": eid,
        "freed_units": freed_units,
        "disposition": disposition,
        "cleanup_status": cleanup_status,
    }


# ------------------------------------------------------------------
# Read-only log path query and bounded cross-platform process cleanup
# ------------------------------------------------------------------


def lease_cleanup_log_path(runtime_directory: Path, exploration_id: str) -> Path:
    """Return `<session>/runtime/hooks/lease_cleanup-<id>.log`."""
    return (
        runtime_directory / HOOKS_DIR_NAME / f"lease_cleanup-{exploration_id.strip()}.log"
    ).resolve()


async def run_lease_cleanup_command(
    session_directory: Path,
    runtime_directory: Path,
    exploration_id: str,
    command: str,
    *,
    reason: str,
    timeout_seconds: float = LEASE_CLEANUP_TIMEOUT_SECONDS,
) -> tuple[bool, str, Path]:
    """Execute a lease's registered shell `cleanup_command` with hard timeout and atomic log capture."""
    eid = exploration_id.strip()
    log_path = lease_cleanup_log_path(runtime_directory, eid)
    session_dir_str = str(session_directory.resolve())
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "FRSI_SESSION_DIR": session_dir_str,
        "FRSI_EXPLORATION_ID": eid,
    }
    timed_out = False
    exit_code: int | None = None
    output_text = ""
    launch_error = ""

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=session_dir_str,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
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
    except OSError as error:
        launch_error = str(error)

    log_lines = [
        f"exploration_id: {eid}",
        f"reason: {reason}",
        f"cleanup_command: {command}",
        f"timeout_seconds: {timeout_seconds}",
        f"timed_out: {timed_out}",
        f"exit_code: {exit_code}",
    ]
    if launch_error:
        log_lines.append(f"launch_error: {launch_error}")
    log_lines.append("--- output ---")
    log_lines.append(output_text.rstrip())
    write_private_text(log_path, "\n".join(log_lines).rstrip() + "\n")

    if launch_error:
        return False, f"launch_error ({launch_error}; log: {log_path})", log_path
    if timed_out:
        return (
            False,
            f"timed_out after {timeout_seconds:.0f}s (log: {log_path})",
            log_path,
        )
    if exit_code == 0:
        return True, f"cleanup_succeeded (exit 0; log: {log_path})", log_path
    return False, f"cleanup_exit_{exit_code} (log: {log_path})", log_path


async def terminate_local_pid_tree(
    pid: int | None,
    *,
    grace_seconds: float = 1.5,
) -> bool:
    """Terminate a detached local `pid` and its recursive children across macOS, Linux, and Windows.

    Returns `True` once `pid` is confirmed dead (or was `None` / already exited). Never signals the
    current ForeRSI host PID or process group.
    """
    host_pid = os.getpid()
    if pid is None or pid <= 0 or pid == host_pid:
        return True
    if not is_pid_alive(pid):
        return True

    seen_children: dict[int, psutil.Process] = {}
    root_proc: psutil.Process | None = None
    with suppress(psutil.Error, OSError):
        root_proc = psutil.Process(pid)
        for child in root_proc.children(recursive=True):
            if child.pid != host_pid:
                seen_children.setdefault(child.pid, child)

    is_safe_pgrp_leader = False
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError, OSError):
            target_pgid = os.getpgid(pid)
            host_pgid = os.getpgid(host_pid)
            is_safe_pgrp_leader = target_pgid == pid and target_pgid != host_pgid

    if grace_seconds > 0:
        if sys.platform != "win32":
            if is_safe_pgrp_leader:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pid, signal.SIGTERM)
            else:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.kill(pid, signal.SIGTERM)
        elif root_proc is not None:
            with suppress(psutil.Error, OSError):
                root_proc.terminate()
        for child in seen_children.values():
            with suppress(psutil.Error, OSError):
                child.terminate()

        wait_targets = [
            *(list(seen_children.values())),
            *([root_proc] if root_proc is not None else []),
        ]
        if wait_targets:
            with suppress(psutil.Error, OSError):
                await asyncio.to_thread(psutil.wait_procs, wait_targets, timeout=grace_seconds)

    if is_pid_alive(pid) or any(is_pid_alive(cid) for cid in seen_children):
        if root_proc is not None:
            with suppress(psutil.Error, OSError):
                for child in root_proc.children(recursive=True):
                    if child.pid != host_pid:
                        seen_children.setdefault(child.pid, child)
        if sys.platform == "win32":
            with suppress(OSError):
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/T",
                    "/F",
                    "/PID",
                    str(pid),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                with suppress(TimeoutError, OSError):
                    async with asyncio.timeout(2.5):
                        await killer.wait()
        elif is_safe_pgrp_leader:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGKILL)
        else:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signal.SIGKILL)

        for child in seen_children.values():
            with suppress(psutil.Error, OSError):
                child.kill()
        wait_targets = [
            *(list(seen_children.values())),
            *([root_proc] if root_proc is not None else []),
        ]
        if wait_targets:
            with suppress(psutil.Error, OSError):
                await asyncio.to_thread(psutil.wait_procs, wait_targets, timeout=1.0)

    return not is_pid_alive(pid)


def is_pid_alive(pid: int | None) -> bool:
    """Return `True` when local `pid` exists and has not exited."""
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True
