# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Background experiment process-tree liveness, stall sampling, and per-unit warm state."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.task import TaskSubmission

    from ..agents.experimenter import ExperimenterAgent

__all__ = [
    "ACTIVITY_SAMPLE_INTERVAL_SECONDS",
    "DEFAULT_CHECK_INTERVAL_SECONDS",
    "MAX_CHECK_INTERVAL_SECONDS",
    "MIN_CHECK_INTERVAL_SECONDS",
    "MIN_OVERRUN_CHECK_SECONDS",
    "PID_POLL_INTERVAL_SECONDS",
    "PID_STALL_CHECK_INTERVAL_SECONDS",
    "PROCESS_TREE_STALL_SECONDS",
    "RunningExperiment",
    "UnitWarmState",
    "derive_resource_units",
    "is_tracked_pid_running",
    "sample_directory_activity",
    "sample_process_tree_activity",
    "tracked_pid_create_time",
]

DEFAULT_CHECK_INTERVAL_SECONDS = 60.0
PID_STALL_CHECK_INTERVAL_SECONDS = 300.0
PROCESS_TREE_STALL_SECONDS = 180.0
ACTIVITY_SAMPLE_INTERVAL_SECONDS = 15.0
MIN_OVERRUN_CHECK_SECONDS = 45.0
MIN_CHECK_INTERVAL_SECONDS = 5.0
MAX_CHECK_INTERVAL_SECONDS = 1800.0
PID_POLL_INTERVAL_SECONDS = 2.0


@dataclass
class RunningExperiment:
    """Live tracking record for one background experiment owned by a resident Experimenter."""

    exploration_id: str
    owner: ExperimenterAgent
    started_at: float
    next_check_at: float
    check_interval_seconds: float = DEFAULT_CHECK_INTERVAL_SECONDS
    note: str = ""
    pid: int | None = None
    pid_created_at: float | None = None
    pid_exited: bool = False
    # Units leased by this run until it settles.
    units: tuple[str, ...] = ()
    last_sampled_at: float = 0.0
    last_activity_at: float = 0.0
    last_activity_signature: tuple[object, ...] | None = None
    stall_wake_count: int = 0
    overrun_woken: bool = False
    wake_reason: str | None = None

    def is_pid_alive(self) -> bool | None:
        """Return non-mutating liveness (`True`, `False`, or `None` when no local PID is tracked)."""
        if self.pid is None:
            return None
        if self.pid_exited:
            return False
        return is_tracked_pid_running(self.pid, self.pid_created_at)

    def refresh_pid(
        self,
        now: float,
        *,
        artifacts_dir: Path | None = None,
        estimated_seconds: int | None = None,
    ) -> None:
        """Advance PID exit, process-tree/artifact stall state, and estimate-overrun wakeups.

        Called solely by `ExperimentSubflow.watch_running_experiments` and `due_running_ids` so
        read-only snapshots (`describe_member_runs`, `describe_peer_runs`, `watchdog_snapshot`)
        never mutate stall backoff or check deadlines as a side effect.
        """
        if self.last_activity_at <= 0.0:
            self.last_activity_at = self.started_at
        if (
            self.pid is not None
            and not self.pid_exited
            and not is_tracked_pid_running(self.pid, self.pid_created_at)
        ):
            self.pid_exited = True
            self.wake_reason = "pid_exited"
            self.next_check_at = min(self.next_check_at, now)
            return

        if (
            estimated_seconds is not None
            and not self.overrun_woken
            and (now - self.started_at)
            >= max(
                float(estimated_seconds) * 1.25,
                float(estimated_seconds) + MIN_OVERRUN_CHECK_SECONDS,
            )
        ):
            self.overrun_woken = True
            self.wake_reason = "overran_estimate"
            self.next_check_at = min(self.next_check_at, now)

        if self.pid is None or self.pid_exited:
            return
        if (now - self.last_sampled_at) < ACTIVITY_SAMPLE_INTERVAL_SECONDS:
            return
        self.last_sampled_at = now
        sig = (
            sample_process_tree_activity(self.pid, self.pid_created_at),
            sample_directory_activity(artifacts_dir),
        )
        if self.last_activity_signature is None:
            self.last_activity_signature = sig
            self.last_activity_at = now
            return
        if sig != self.last_activity_signature:
            self.last_activity_signature = sig
            self.last_activity_at = now
            if self.wake_reason == "stalled_process_tree":
                self.wake_reason = None
            return
        stall_threshold = min(
            MAX_CHECK_INTERVAL_SECONDS,
            PROCESS_TREE_STALL_SECONDS * (2 ** min(3, self.stall_wake_count)),
        )
        if (now - self.last_activity_at) >= stall_threshold:
            self.stall_wake_count += 1
            self.last_activity_at = now
            self.wake_reason = "stalled_process_tree"
            self.next_check_at = min(self.next_check_at, now)


@dataclass
class UnitWarmState:
    """Ephemeral warm lineage and cache/daemon state held on a physical resource unit."""

    owner: ExperimenterAgent | None = None
    last_item_id: str | None = None
    lineage_ids: frozenset[str] = frozenset()
    note: str = ""
    updated_at: float = 0.0


def derive_resource_units(submission: TaskSubmission) -> dict[str, str]:
    """Return configured `experiment_resources.units`, or the default `'shared'` pool entry."""
    return submission.constraints.resources.experiment_resources.units or {
        "shared": "Use the task's undivided measurement budget exclusively within its stated limits."
    }


def tracked_pid_create_time(pid: int) -> float | None:
    """Return `psutil.Process(pid).create_time()` when readable, or `None` if exited or restricted."""
    if pid <= 0:
        return None
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        return None


def is_tracked_pid_running(pid: int, created_at: float | None) -> bool:
    """Return True when local `pid` exists, matches `created_at`, and has not exited into zombie state."""
    if pid <= 0:
        return False
    try:
        proc = psutil.Process(pid)
        if created_at is not None and abs(proc.create_time() - created_at) > 1.0:
            return False
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except psutil.AccessDenied:
        return created_at is None and psutil.pid_exists(pid)
    except (psutil.Error, OSError):
        return False


def sample_process_tree_activity(
    pid: int,
    created_at: float | None,
) -> tuple[float, tuple[tuple[int, float], ...]] | None:
    """Sample cumulative CPU seconds and live child identities across `pid`'s local process tree."""
    if pid <= 0:
        return None
    try:
        root = psutil.Process(pid)
        if created_at is not None and abs(root.create_time() - created_at) > 1.0:
            return None
        processes = [root, *root.children(recursive=True)]
    except (psutil.Error, OSError):
        return None

    total_cpu = 0.0
    child_identities: list[tuple[int, float]] = []
    for index, proc in enumerate(processes):
        try:
            times = proc.cpu_times()
            total_cpu += float(times.user + times.system)
            total_cpu += float(
                getattr(times, "children_user", 0.0) + getattr(times, "children_system", 0.0)
            )
            if index > 0:
                child_identities.append((proc.pid, round(proc.create_time(), 1)))
        except (psutil.Error, OSError):
            continue
    child_identities.sort()
    return (round(total_cpu, 2), tuple(child_identities))


def sample_directory_activity(directory: Path | None) -> tuple[int, int, int]:
    """Return `(file_count, latest_mtime_ns, total_bytes)` across regular files under `directory`."""
    if directory is None or not directory.is_dir():
        return (0, 0, 0)
    count = 0
    latest_mtime_ns = 0
    total_bytes = 0
    try:
        for candidate in directory.rglob("*"):
            try:
                st = candidate.stat(follow_symlinks=False)
            except OSError:
                continue
            if not S_ISREG(st.st_mode):
                continue
            count += 1
            latest_mtime_ns = max(latest_mtime_ns, st.st_mtime_ns)
            total_bytes += st.st_size
    except OSError:
        return (count, latest_mtime_ns, total_bytes)
    return (count, latest_mtime_ns, total_bytes)
