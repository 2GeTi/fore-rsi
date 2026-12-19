# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cohesive per-experiment state (`ExperimentEntry`), PID/stall tracking, and warm unit state."""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG
from time import monotonic
from typing import TYPE_CHECKING, Literal

import psutil

from forersi.utils.process import process_create_time
from forersi.workflow_runtimes.experiment_report import EXPERIMENT_REPORT_FILENAME

from ..checkpoint import ExperimentQueueHint, InterruptedRunCheckpoint

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskSubmission

    from ..agents.experimenter import ExperimenterAgent

__all__ = [
    "ACTIVITY_SAMPLE_INTERVAL_SECONDS",
    "AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS",
    "DEFAULT_CHECK_INTERVAL_SECONDS",
    "EXTERNAL_CAPACITY_BACKOFF_SECONDS",
    "MAX_CHECK_INTERVAL_SECONDS",
    "MIN_CHECK_INTERVAL_SECONDS",
    "MIN_OVERRUN_CHECK_SECONDS",
    "PID_POLL_INTERVAL_SECONDS",
    "PID_STALL_CHECK_INTERVAL_SECONDS",
    "PROCESS_TREE_STALL_SECONDS",
    "ExperimentEntry",
    "ExperimentMode",
    "ExperimentPhase",
    "MemberCapacityMode",
    "RunningExperiment",
    "UnitWarmState",
    "derive_resource_units",
    "is_tracked_pid_running",
    "sample_directory_activity",
    "sample_process_tree_activity",
    "tracked_pid_create_time",
]

DEFAULT_CHECK_INTERVAL_SECONDS = 60.0
AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS = 360.0
EXTERNAL_CAPACITY_BACKOFF_SECONDS = 30.0
PID_STALL_CHECK_INTERVAL_SECONDS = 300.0
PROCESS_TREE_STALL_SECONDS = 600.0
ACTIVITY_SAMPLE_INTERVAL_SECONDS = 15.0
MIN_OVERRUN_CHECK_SECONDS = 45.0
MIN_CHECK_INTERVAL_SECONDS = 5.0
MAX_CHECK_INTERVAL_SECONDS = 1800.0
PID_POLL_INTERVAL_SECONDS = 2.0

type ExperimentMode = Literal["team", "external"]
type ExperimentPhase = Literal["queued", "launching", "running", "cleanup_pending"]
type MemberCapacityMode = Literal["normal", "multiplex_once", "paused"]


@dataclass
class RunningExperiment:
    """Live OS process, stall-sampling, and reminder-timer state for a detached background run."""

    started_at: float
    next_check_at: float
    note: str = ""
    pid: int | None = None
    pid_created_at: float | None = None
    pid_exited: bool = False
    exited_at: float | None = None
    last_sampled_at: float = 0.0
    last_activity_at: float = 0.0
    last_activity_signature: tuple[object, ...] | None = None
    stall_wake_count: int = 0
    stalled_owner: str | None = None
    early_check_scheduled: bool = False
    early_check_woken: bool = False
    overrun_woken: bool = False
    report_ready_woken: bool = False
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
        """Advance PID exit, report-file readiness, stall state, and estimate-overrun wakeups.

        Only tracking, dispatch and recovery advance timers. Snapshots are read-only.
        """
        if self.last_activity_at <= 0.0:
            self.last_activity_at = self.started_at
        if (
            not self.report_ready_woken
            and artifacts_dir is not None
            and (artifacts_dir.parent / EXPERIMENT_REPORT_FILENAME).is_file()
        ):
            self.report_ready_woken = True
            if self.exited_at is None and (
                self.pid is None or not is_tracked_pid_running(self.pid, self.pid_created_at)
            ):
                self.exited_at = now
            self.wake_reason = "report_file_ready"
            self.next_check_at = min(self.next_check_at, now)
            return
        if (
            self.pid is not None
            and not self.pid_exited
            and not is_tracked_pid_running(self.pid, self.pid_created_at)
        ):
            self.pid_exited = True
            if self.exited_at is None:
                self.exited_at = now
            self.wake_reason = "pid_exited"
            self.next_check_at = min(self.next_check_at, now)
            return

        if self.early_check_scheduled and not self.early_check_woken and now >= self.next_check_at:
            self.early_check_woken = True
            if self.wake_reason is None:
                self.wake_reason = "periodic_progress_check"

        if estimated_seconds is not None and not self.overrun_woken:
            overrun_threshold = max(
                estimated_seconds * 1.25, estimated_seconds + MIN_OVERRUN_CHECK_SECONDS
            )
            if now >= self.started_at + overrun_threshold:
                self.overrun_woken = True
                self.wake_reason = "overran_estimate"
                self.next_check_at = min(self.next_check_at, now)

        if self.pid_exited:
            return
        if now < self.last_sampled_at + ACTIVITY_SAMPLE_INTERVAL_SECONDS:
            return
        self.last_sampled_at = now
        process = (
            sample_process_tree_activity(self.pid, self.pid_created_at)
            if self.pid is not None
            else None
        )
        artifacts = sample_directory_activity(artifacts_dir)
        sig = (process, artifacts)
        if sig != self.last_activity_signature:
            # A first sample of an empty remote workspace is not a heartbeat.
            file_count, _, _ = artifacts
            if self.last_activity_signature is not None or self.pid is not None or file_count:
                self.last_activity_at = now
            self.last_activity_signature = sig
            self.stall_wake_count = 0
            self.stalled_owner = None
            if self.wake_reason in ("stalled_process_tree", "stall_takeover"):
                self.wake_reason = None
            return
        stall_threshold = min(
            MAX_CHECK_INTERVAL_SECONDS,
            PROCESS_TREE_STALL_SECONDS * (2 ** min(3, self.stall_wake_count)),
        )
        if now >= self.last_activity_at + stall_threshold:
            self.stall_wake_count += 1
            self.last_activity_at = now
            self.wake_reason = "stalled_process_tree"
            self.next_check_at = min(self.next_check_at, now)


@dataclass
class ExperimentEntry:
    """Single source of truth for one queued, active, or cleanup-held experiment in `ExperimentSubflow`.

    Phase transitions (`mode="team"`):
        `queued` (+ optional `resume_pin`)
            --> `assign_launch(owner, units, now)`      --> `launching`
            --> `start_running(owner, units, run)`      --> `running`
            +-- `defer_to_queue(member)`                --> `queued` (`leased_units=()`)
            +-- `suspend_for_resume(...)`               --> `queued` (`resume_pin` populated)
            +-- `hold_for_cleanup(units)`               --> `cleanup_pending` (`owner=None`)
            +-- `resources_released=True`               --> removed from `ExperimentSubflow.entries`
    """

    exploration_id: str
    completion: asyncio.Future[str]
    mode: ExperimentMode = "team"
    phase: ExperimentPhase = "queued"
    owner: ExperimenterAgent | None = None
    leased_units: tuple[str, ...] = ()
    started_at: float | None = None
    launch_note: str = ""
    running: RunningExperiment | None = None
    resume_pin: InterruptedRunCheckpoint | None = None
    hint: ExperimentQueueHint = field(default_factory=ExperimentQueueHint)
    deferred_by: set[ExperimenterAgent] = field(default_factory=set)
    retry_not_before: float = 0.0
    cleanup_since: float = 0.0
    cleanup_escalated: bool = False
    last_reclaimer: str | None = None

    @property
    def is_team_waiting(self) -> bool:
        """Return True when waiting in the team dispatch queue (`mode='team'`, `phase='queued'`)."""
        return self.mode == "team" and self.phase == "queued"

    @property
    def is_active_assignment(self) -> bool:
        """Return True while leased to an active Experimenter (`launching` or `running`)."""
        return self.mode == "team" and self.phase in ("launching", "running")

    def claimed_units(self, valid_units: Collection[str]) -> tuple[str, ...]:
        """Return configured resource unit IDs currently leased or resume-pinned by this entry."""
        if self.mode != "team":
            return ()
        raw: Collection[str]
        if self.leased_units:
            raw = self.leased_units
        elif self.phase == "queued" and self.resume_pin is not None:
            raw = self.resume_pin.units
        else:
            return ()
        return tuple(unit for unit in dict.fromkeys(raw) if unit in valid_units)

    def assign_launch(
        self,
        owner: ExperimenterAgent,
        units: tuple[str, ...],
        now: float,
        *,
        note: str = "",
    ) -> None:
        """Transition a `queued` entry to `launching` on `owner` with initial `units`."""
        self.mode = "team"
        self.phase = "launching"
        self.owner = owner
        self.leased_units = units
        self.started_at = now
        self.launch_note = note
        self.running = None
        self.retry_not_before = 0.0

    def cancel_unstarted_launch(self) -> None:
        """Roll a `launching` entry back to `queued` when dispatch aborts before the LLM turn runs."""
        self.phase = "queued"
        self.owner = None
        self.leased_units = ()
        self.started_at = None
        self.launch_note = ""
        self.running = None

    def start_running(
        self,
        owner: ExperimenterAgent,
        units: tuple[str, ...],
        run: RunningExperiment,
    ) -> None:
        """Transition an entry to detached background execution (`phase='running'`)."""
        self.mode = "team"
        self.phase = "running"
        self.owner = owner
        self.leased_units = units
        self.started_at = run.started_at
        self.launch_note = ""
        self.running = run
        self.resume_pin = None

    def defer_to_queue(
        self,
        member: ExperimenterAgent,
        *,
        peers: Collection[ExperimenterAgent] = (),
        backoff_until: float = 0.0,
    ) -> InterruptedRunCheckpoint | None:
        """Release pre-leased units back to the shared pool and record capacity deferral or backoff."""
        prior_pin = self.resume_pin
        self.phase = "queued"
        self.owner = None
        self.leased_units = ()
        self.started_at = None
        self.launch_note = ""
        self.running = None
        self.resume_pin = None
        if backoff_until > 0.0:
            self.retry_not_before = backoff_until
            self.deferred_by.clear()
        else:
            self.retry_not_before = 0.0
            self.deferred_by.add(member)
            self.deferred_by.update(peers)
        return prior_pin

    def hold_for_cleanup(self, locked_units: tuple[str, ...]) -> None:
        """Lock `locked_units` under `phase='cleanup_pending'` until host cleanup is confirmed."""
        self.phase = "cleanup_pending"
        self.cleanup_since = monotonic()
        self.last_reclaimer = self.owner.agent_name if self.owner else None
        self.owner = None
        self.leased_units = locked_units
        self.launch_note = ""
        self.running = None
        self.resume_pin = None
        self.deferred_by.clear()

    def suspend_for_resume(
        self,
        *,
        fallback_owner: ExperimenterAgent | None = None,
        clear_owner: bool = False,
    ) -> InterruptedRunCheckpoint:
        """Park an in-flight `launching`/`running` entry back to `queued` with a durable `resume_pin`."""
        effective_owner = self.owner or fallback_owner
        if clear_owner:
            owner_name = None
        elif effective_owner is not None:
            owner_name = effective_owner.get_full_name()
        elif self.resume_pin is not None:
            owner_name = self.resume_pin.owner
        else:
            owner_name = None

        units = list(
            self.leased_units or (self.resume_pin.units if self.resume_pin is not None else ())
        )
        pid = (
            self.running.pid
            if self.running is not None
            else (self.resume_pin.pid if self.resume_pin is not None else None)
        )
        pid_created_at = (
            self.running.pid_created_at
            if self.running is not None
            else (self.resume_pin.pid_created_at if self.resume_pin is not None else None)
        )
        note = (
            self.running.note
            if self.running is not None
            else (self.launch_note or (self.resume_pin.note if self.resume_pin is not None else ""))
        )
        pin = InterruptedRunCheckpoint(
            owner=owner_name,
            units=units,
            pid=pid,
            pid_created_at=pid_created_at,
            note=note,
        )
        self.phase = "queued"
        self.owner = None
        self.leased_units = ()
        self.started_at = None
        self.running = None
        self.resume_pin = pin
        return pin

    def to_interrupted_checkpoint(self) -> InterruptedRunCheckpoint | None:
        """Project active leases, background PIDs, cleanup holds, or resume pins for `checkpoint.json`."""
        if self.mode != "team":
            return None
        if self.phase == "running" and self.running is not None and self.owner is not None:
            return InterruptedRunCheckpoint(
                owner=self.owner.get_full_name(),
                units=list(self.leased_units),
                pid=self.running.pid,
                pid_created_at=self.running.pid_created_at,
                note=self.running.note,
            )
        if self.phase == "launching" and self.owner is not None:
            return InterruptedRunCheckpoint(
                owner=self.owner.get_full_name(),
                units=list(self.leased_units),
                note=self.launch_note
                or (self.resume_pin.note if self.resume_pin is not None else ""),
            )
        if self.phase == "cleanup_pending" and self.leased_units:
            return InterruptedRunCheckpoint(units=list(self.leased_units))
        if self.phase == "queued" and self.resume_pin is not None:
            return self.resume_pin.model_copy(deep=True)
        return None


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
    """Return `process_create_time(psutil.Process(pid))` when readable, or `None` if exited or restricted."""
    if pid <= 0:
        return None
    try:
        return process_create_time(psutil.Process(pid))
    except (psutil.Error, OSError):
        return None


def is_tracked_pid_running(pid: int, created_at: float | None) -> bool:
    """Return True when local `pid` exists, matches `created_at`, and has not exited into zombie state."""
    if pid <= 0:
        return False
    try:
        proc = psutil.Process(pid)
        if created_at is not None and abs(process_create_time(proc) - created_at) > 1.0:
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
        if created_at is not None and abs(process_create_time(root) - created_at) > 1.0:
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
                child_identities.append((proc.pid, round(process_create_time(proc), 1)))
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
