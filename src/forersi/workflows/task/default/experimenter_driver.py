# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Minimal `ExperimenterDriver` owning per-seat eval dirs, open queue, and check-in timers.

Enforces only irreducible physical boundaries:
  - Per-seat dirs `<session>/runtime/eval/workers/<seat>/` (isolated writes, peer-readable,
    optional `cleanup.sh` run ONLY on explicit stop/termination, never on pause).
  - Physical hidden holdout dir `<output_dir>/.private_eval/<session>/` (outside `<session>`, invisible to `Explorer`).
  - Objective `submit_result` writes to `ExplorationPool` with immediate `Explorer` wakeup.
  - Zero-token `$0` sleep when queue and background check-in timers are empty.

Worker lifecycle:
    STUDY_ENVIRONMENT (worker 0 prepares runtime/eval/workers/<seat>/ and unblocks #0)
        --> AWAIT_QUEUE ($0 sleep until queue item, peer message, or check-in timer fires)
            --> RUN_EXPERIMENT (full queue & peers -> submit_result / schedule_checkin / return_experiment)
                --> 55% compaction rotation check --> AWAIT_QUEUE
"""

from __future__ import annotations

import asyncio
import os
import posixpath
import re
import shutil
import signal
import sys
import time
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import psutil

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.agent_scheduler import AllocationProfileTuple, ModelSettings
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.evaluation.report import (
    ExperimentMetricResult,
    ExperimentResultRecord,
    format_explorer_result_block,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    Turn1Briefing,
    VerifiedFact,
    archive_unspawned_member_retirement,
    build_default_boundary_briefing,
    check_boundary_rotation_due,
    finalize_quota_failover_handoff,
    prepare_quota_failover_successor,
    retire_agent_onto_successor_seat,
)
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentTurnError,
    MemberTurnFaultGuard,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    isolate_local_worker_fault,
)
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint

from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EvaluationMode,
)
from .state_machine import EXPERIMENTER_STATE_GRAPH, ExperimenterStep
from .tools import ExperimenterAgent

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "CLEANUP_SCRIPT_NAME",
    "EVAL_DIR_NAME",
    "EVAL_WORKERS_DIR_NAME",
    "PRIVATE_EVAL_DIR_NAME",
    "ExperimentResultRecord",
    "ExperimenterDriver",
    "ExperimenterSlot",
    "cleanup_eval_workers_on_stop",
    "clear_eval_cleanup_marker",
]

EVAL_DIR_NAME = "eval"
EVAL_WORKERS_DIR_NAME = "workers"
PRIVATE_EVAL_DIR_NAME = "private_eval"
CLEANUP_SCRIPT_NAME = "cleanup.sh"
_CLEANUP_DONE_MARKER_NAME = ".cleanup_done"
_CLEANUP_TIMEOUT_SECONDS = 30.0
_NEW_QUEUE_DEBOUNCE_SECONDS = 60.0
_ACTIVE_EVAL_STATUSES = ("queued_for_experiment", "experimenting")
_LOWER_IS_BETTER_TOKENS: frozenset[str] = frozenset(
    {
        "loss",
        "mae",
        "mse",
        "rmse",
        "err",
        "error",
        "ms",
        "sec",
        "seconds",
        "hours",
        "latency",
        "runtime",
        "cost",
    }
)
_DIAGNOSTIC_LABEL_PREFIXES: tuple[str, ...] = (
    "fast_early_stop",
    "early_stop",
    "smoke",
    "diag",
    "debug",
)


def _infer_metric_direction(name: str) -> Literal["higher", "lower"]:
    """Infer optimization direction from normalized metric name tokens."""
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", name.strip().lower()) if tok]
    if not tokens:
        return "higher"
    if tokens[-1] in _LOWER_IS_BETTER_TOKENS or tuple(tokens[-3:]) == ("ms", "per", "step"):
        return "lower"
    return "higher"


@dataclass(slots=True)
class ExperimenterSlot:
    """Single-owner state for one `Experimenter` worker seat."""

    worker_index: int
    saved_agent_name: str = ""
    agent: ExperimenterAgent | None = None
    task: asyncio.Task[None] | None = None
    wake_event: asyncio.Event = field(default_factory=asyncio.Event)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    running: bool = False
    turn_active: bool = False
    observed_epoch: int = 0
    claimed_ids: set[str] = field(default_factory=set)
    turn_claimed_ids: set[str] = field(default_factory=set)
    explicit_checkin_ids: set[str] | None = None
    preferred_settings: tuple[ModelSettings, AllocationProfileTuple] | None = None

    @property
    def seat_name(self) -> str:
        """Return the live or saved seat name for this worker slot."""
        if self.agent is not None:
            return self.agent.agent_name
        return self.saved_agent_name or f"experimenter-{self.worker_index + 1}"


@dataclass(slots=True)
class _CheckinTimer:
    wake_at_monotonic: float
    note: str
    queue_epoch_at_schedule: int
    scheduled_at_monotonic: float = field(default_factory=time.monotonic)
    watch_pids: tuple[int, ...] = ()
    watch_paths: tuple[tuple[Path, float | None], ...] = ()
    watch_done_paths: tuple[tuple[Path, tuple[int, int, int] | None], ...] = ()


def _path_mtime_or_none(path: Path) -> float | None:
    with suppress(OSError):
        return path.stat().st_mtime
    return None


def _path_sentinel_sig_or_none(path: Path) -> tuple[int, int, int] | None:
    """Snapshot `(st_ino, st_mtime_ns, st_size)` for atomic completion-sentinel transition detection."""
    with suppress(OSError):
        st = path.stat()
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    return None


def _check_timer_watch_triggered(timer: _CheckinTimer) -> str | None:
    """Return a wakeup reason at $0 tokens when any watched PID exits, path updates, or done sentinel appears/replaces."""
    for pid in timer.watch_pids:
        if pid <= 1:
            continue
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return f"Watched background process PID {pid} exited."
        except psutil.NoSuchProcess:
            return f"Watched background process PID {pid} exited."
        except psutil.Error:
            continue
    for path, initial_sig in timer.watch_done_paths:
        current_sig = _path_sentinel_sig_or_none(path)
        if current_sig is None:
            continue
        if initial_sig is None:
            return f"Watched completion sentinel appeared: {path}."
        init_ino, init_mtime_ns, init_size = initial_sig
        cur_ino, cur_mtime_ns, cur_size = current_sig
        if init_ino and cur_ino:
            if cur_ino != init_ino:
                return f"Watched completion sentinel replaced: {path}."
            if init_size == 0 and cur_size == 0 and cur_mtime_ns > init_mtime_ns:
                return f"Watched completion sentinel updated: {path}."
        elif cur_mtime_ns > init_mtime_ns:
            return f"Watched completion sentinel updated: {path}."
    for path, initial_mtime in timer.watch_paths:
        current_mtime = _path_mtime_or_none(path)
        if current_mtime is None:
            continue
        if initial_mtime is None or current_mtime > initial_mtime:
            return f"Watched output path updated: {path}."
    return None


def _cleanup_done_marker_path(session_directory: Path) -> Path:
    return (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / EVAL_DIR_NAME
        / _CLEANUP_DONE_MARKER_NAME
    )


def clear_eval_cleanup_marker(session_directory: Path) -> None:
    """Clear the stop-cleanup marker when a session activates or resumes."""
    with suppress(OSError):
        _cleanup_done_marker_path(session_directory).unlink(missing_ok=True)


def _logical_seat_name(seat_name: str) -> str:
    """Map generational seat names (e.g. `experimenter-1-2`) to their stable logical seat (`experimenter-1`)."""
    cleaned = seat_name.strip()
    if not cleaned:
        return "experimenter-1"
    role_prefix, seat_num, _ = parse_member_seat_and_generation(cleaned)
    if role_prefix and seat_num >= 1:
        return f"{role_prefix}-{seat_num}"
    return cleaned


def _ancestor_pids(pid: int) -> set[int]:
    """Return `pid` together with all live ancestor PIDs so cleanup never targets itself or its caller."""
    protected = {pid}
    with suppress(psutil.Error, OSError):
        proc = psutil.Process(pid)
        while (parent := proc.parent()) is not None and parent.pid not in protected:
            protected.add(parent.pid)
            proc = parent
    return protected


def _reap_local_eval_processes(session_directory: Path, workers_root: Path) -> list[int]:
    """Reap surviving local background processes/groups belonging to this session's eval workers or workspaces."""
    session_root = session_directory.resolve()
    workspaces_root = (session_root / WorkflowConfig.WORKSPACES_DIR_NAME).resolve()
    protected_pids = _ancestor_pids(os.getpid())
    my_pgid = os.getpgrp() if sys.platform != "win32" else None
    matched: dict[int, psutil.Process] = {}

    if workers_root.is_dir():
        for pid_file in workers_root.glob("*/*.pid"):
            if pid_file.is_symlink() or not pid_file.is_file():
                continue
            with suppress(OSError, ValueError):
                for token in pid_file.read_text(encoding="utf-8", errors="ignore").split():
                    if token.isdigit():
                        pid = int(token)
                        if pid > 1 and pid not in protected_pids:
                            with suppress(psutil.Error):
                                matched[pid] = psutil.Process(pid)

    scoped_roots = tuple(p for p in (workers_root, workspaces_root) if p.is_dir())
    if scoped_roots:
        for proc in psutil.process_iter(["pid", "cwd"]):
            pid = proc.pid
            if pid <= 1 or pid in protected_pids or pid in matched:
                continue
            raw_cwd = proc.info.get("cwd")
            if isinstance(raw_cwd, str) and raw_cwd:
                with suppress(OSError, ValueError):
                    cwd_path = Path(raw_cwd).resolve()
                    if any(cwd_path.is_relative_to(root) for root in scoped_roots):
                        matched[pid] = proc

    if not matched:
        return []

    to_terminate: dict[int, psutil.Process] = {}
    for pid, proc in matched.items():
        with suppress(psutil.Error):
            for child in proc.children(recursive=True):
                if child.pid not in protected_pids:
                    to_terminate[child.pid] = child
        to_terminate[pid] = proc

    reaped_pids: list[int] = sorted(to_terminate)
    signaled_pgids: set[int] = set()
    if sys.platform != "win32":
        for pid in reaped_pids:
            with suppress(OSError):
                pgid = os.getpgid(pid)
                if pgid == pid and pgid != my_pgid and pgid not in signaled_pgids:
                    os.killpg(pgid, signal.SIGTERM)
                    signaled_pgids.add(pgid)
    for proc in to_terminate.values():
        with suppress(psutil.Error):
            proc.terminate()

    _, alive = psutil.wait_procs(list(to_terminate.values()), timeout=2.0)
    if alive:
        if sys.platform != "win32":
            for pgid in signaled_pgids:
                with suppress(OSError):
                    os.killpg(pgid, signal.SIGKILL)
        for proc in alive:
            with suppress(psutil.Error):
                proc.kill()
        psutil.wait_procs(alive, timeout=1.0)
    return reaped_pids


async def cleanup_eval_workers_on_stop(
    session_directory: Path,
    *,
    reason: str,
    timeout_seconds: float = _CLEANUP_TIMEOUT_SECONDS,
) -> list[tuple[str, bool, str]]:
    """Run optional `cleanup.sh` scripts and reap surviving local eval process trees strictly once on explicit stop/delete.

    Never invoked on `--pause-after-cost`, operator pause, or standby. Idempotent across host
    finalization, CLI `forersi stop`, and `forersi delete` via `<session>/runtime/eval/.cleanup_done`.
    """
    marker_path = _cleanup_done_marker_path(session_directory)
    if marker_path.is_file():
        return []
    workers_root = (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / EVAL_DIR_NAME
        / EVAL_WORKERS_DIR_NAME
    )
    scripts = (
        [
            (entry.name, entry.resolve(), script.resolve())
            for entry in sorted(workers_root.iterdir())
            if entry.is_dir()
            and not entry.is_symlink()
            and (script := entry / CLEANUP_SCRIPT_NAME).is_file()
            and not script.is_symlink()
        ]
        if workers_root.is_dir()
        else []
    )

    with suppress(OSError):
        write_private_text(
            marker_path,
            f"reason: {reason}\ncompleted_at_utc: {datetime.now(UTC).isoformat(timespec='seconds')}\n",
        )

    async def _run_one(seat: str, worker_dir: Path, script: Path) -> tuple[str, bool, str]:
        env = {**os.environ, "PYTHONUTF8": "1", "SESSION_DIR": str(session_directory.resolve())}
        bash_bin = shutil.which("bash") or ("/bin/bash" if sys.platform != "win32" else None)
        argv = [bash_bin, str(script)] if bash_bin else [str(script)]
        timed_out, exit_code, output, launch_err = False, None, "", ""
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(worker_dir),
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
                output, exit_code = raw_out.decode("utf-8", errors="replace"), proc.returncode
            except TimeoutError:
                timed_out = True
                await terminate_process_tree(proc, timeout=1.0)
                exit_code = proc.returncode
            finally:
                if proc.returncode is None:
                    await terminate_process_tree(proc, timeout=1.0)
        except OSError as exc:
            launch_err = str(exc)

        with suppress(OSError):
            write_private_text(
                worker_dir / "cleanup.log",
                f"seat: {seat}\nreason: {reason}\ntimed_out: {timed_out}\nexit_code: {exit_code}\n"
                + (f"launch_error: {launch_err}\n" if launch_err else "")
                + f"--- output ---\n{output.rstrip()}\n",
            )
        if launch_err:
            return seat, False, f"launch_error: {launch_err}"
        if timed_out:
            return seat, False, f"timed_out after {timeout_seconds:.0f}s"
        return seat, exit_code == 0, f"exit_{exit_code}"

    outcomes: list[tuple[str, bool, str]] = (
        list(await asyncio.gather(*(_run_one(*item) for item in scripts))) if scripts else []
    )
    reaped = await asyncio.to_thread(_reap_local_eval_processes, session_directory, workers_root)
    if reaped:
        with suppress(OSError):
            write_private_text(
                session_directory.resolve()
                / WorkflowConfig.RUNTIME_DIR_NAME
                / EVAL_DIR_NAME
                / "cleanup_reap.log",
                f"reason: {reason}\nreaped_pids: {', '.join(str(p) for p in reaped)}\n",
            )
        outcomes.append(("local_process_reap", True, f"reaped_{len(reaped)}"))
    return outcomes


class ExperimenterDriver:
    """Single owner of `Experimenter` seats, per-seat eval dirs, open queue, and result recording."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.fifo_queue: deque[str] = deque()
        self.queued_modes: dict[str, EvaluationMode] = {}
        self.item_events: dict[str, asyncio.Event] = {}
        self.env_ready: bool = False
        self.study_in_progress: bool = False
        self._queue_epoch: int = 0
        self._checkin_timers: dict[str, _CheckinTimer] = {}
        self._slots: dict[int, ExperimenterSlot] = {}
        self._experiment_started_at_elapsed: dict[str, float] = {}

    def _slot(self, worker_index: int) -> ExperimenterSlot:
        """Return or initialize the single-owner `ExperimenterSlot` for `worker_index`."""
        return self._slots.setdefault(worker_index, ExperimenterSlot(worker_index=worker_index))

    @property
    def saved_agent_names(self) -> list[str]:
        """Return ordered saved seat names across slots with trailing empty slots trimmed."""
        if not self._slots:
            return []
        max_idx = max(self._slots)
        names = [
            self._slots[idx].saved_agent_name if idx in self._slots else ""
            for idx in range(max_idx + 1)
        ]
        while names and not names[-1]:
            names.pop()
        return names

    # ------------------------------------------------------------------
    # Per-seat eval workspaces & physical `private_eval/` boundaries
    # ------------------------------------------------------------------

    def eval_workers_root(self) -> Path:
        """Return `<session>/runtime/eval/workers`."""
        return (self.workflow.runtime_directory / EVAL_DIR_NAME / EVAL_WORKERS_DIR_NAME).resolve()

    def worker_dir(self, seat_name: str) -> Path:
        """Return and ensure `<session>/runtime/eval/workers/<logical_seat>` (stable across rotations)."""
        logical = _logical_seat_name(seat_name)
        path = (self.eval_workers_root() / logical).resolve()
        path.mkdir(mode=0o755, parents=True, exist_ok=True)
        return path

    def private_eval_dir(self) -> Path:
        """Return `<session.parent>/.private_eval/<session.name>` (physically outside `<session>`, invisible to `Explorer`)."""
        return self.workflow.private_eval_directory

    def _ensure_private_eval_dir(self) -> None:
        """Create the isolated `private_eval` directory at seat setup time (never inside getters)."""
        with suppress(OSError):
            self.private_eval_dir().mkdir(mode=0o700, parents=True, exist_ok=True)

    def peer_worker_dirs(self, own_seat: str) -> list[dict[str, str]]:
        """List peer Experimenter logical seats and their readable working directories."""
        own_logical = _logical_seat_name(own_seat)
        seats = [_logical_seat_name(s) for s in self.active_slot_agent_names()]
        root = self.eval_workers_root()
        if root.is_dir():
            seats.extend(
                _logical_seat_name(entry.name) for entry in sorted(root.iterdir()) if entry.is_dir()
            )
        return [
            {"seat": seat, "dir": str(self.worker_dir(seat))}
            for seat in dict.fromkeys(seats)
            if seat and seat != own_logical
        ]

    # ------------------------------------------------------------------
    # Open queue, self-scheduled timers, and pure objective result recording
    # ------------------------------------------------------------------

    def _worker_wake_event(self, worker_index: int) -> asyncio.Event:
        """Return the dedicated wakeup event for `worker_index`."""
        return self._slot(worker_index).wake_event

    def notify_queue(
        self,
        *,
        worker_index: int | None = None,
        force_recheck: bool = False,
    ) -> None:
        """Wake sleeping Experimenter seat(s) without cross-seat wakeup swallowing."""
        if force_recheck:
            self._queue_epoch += 1
        if worker_index is not None:
            self._slot(worker_index).wake_event.set()
            return
        for slot in tuple(self._slots.values()):
            slot.wake_event.set()

    def enqueue_experiment(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode = "full",
    ) -> None:
        """Add `exploration_id` to the open evaluation queue and wake Experimenters."""
        if not (eid := exploration_id.strip().lstrip("#")):
            return
        self.queued_modes[eid] = (evaluation_mode or "full").strip() or "full"
        if eid not in self.fifo_queue:
            (self.fifo_queue.appendleft if eid == BASELINE_ID else self.fifo_queue.append)(eid)
        self.item_events.setdefault(eid, asyncio.Event()).clear()
        self._queue_epoch += 1
        self.workflow.save_checkpoint()
        self.notify_queue()

    def remove_from_queue(self, exploration_id: str) -> None:
        """Remove `exploration_id` from the pending queue, clear claims, and wake any waiting Explorer."""
        eid = exploration_id.strip().lstrip("#")
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        self._experiment_started_at_elapsed.pop(eid, None)
        for slot in self._slots.values():
            slot.claimed_ids.discard(eid)
            slot.turn_claimed_ids.discard(eid)
            if slot.explicit_checkin_ids is not None:
                slot.explicit_checkin_ids.discard(eid)
        if ev := self.item_events.get(eid):
            ev.set()

    def _worker_index_for_seat(self, seat_name: str) -> int | None:
        logical = _logical_seat_name(seat_name)
        for w_idx, slot in self._slots.items():
            if slot.agent is not None and _logical_seat_name(slot.agent.agent_name) == logical:
                return w_idx
        max_slots = max(
            (max(self._slots) + 1) if self._slots else 0,
            self.workflow.authorized_experimenter_slots(),
        )
        for w_idx in range(max_slots):
            if _logical_seat_name(self._seat_name(w_idx)) == logical:
                return w_idx
        _, seat_num, _ = parse_member_seat_and_generation(seat_name)
        return seat_num - 1 if seat_num >= 1 else None

    def _has_idle_peer_worker(self, worker_index: int, desired: int) -> bool:
        """Return `True` when another authorized Experimenter seat is idle (no active turn, no timer)."""
        for other_idx in range(desired):
            if other_idx == worker_index:
                continue
            other = self._slots.get(other_idx)
            if other is None or not other.running or other.turn_active:
                continue
            if other_idx > 0 and (not self.env_ready or self.study_in_progress):
                continue
            if _logical_seat_name(other.seat_name) in self._checkin_timers:
                continue
            return True
        return False

    def _worker_has_active_claim(self, worker_index: int) -> bool:
        slot = self._slots.get(worker_index)
        if slot is None:
            return False
        if slot.turn_active:
            return True
        return _logical_seat_name(slot.seat_name) in self._checkin_timers

    def _sync_queue_experimenting_statuses_db(self) -> bool:
        """Synchronize `ExplorationPool` `experimenting`/`queued_for_experiment` statuses off-loop."""
        claimed_owners: dict[str, str] = {}
        for slot in tuple(self._slots.values()):
            if not self._worker_has_active_claim(slot.worker_index):
                continue
            owner = slot.seat_name
            for cid in (*slot.claimed_ids, *slot.turn_claimed_ids):
                claimed_owners.setdefault(cid, owner)

        changed = False
        now_elapsed = float(self.workflow.task.elapsed_seconds)
        active_fifo = set(self.fifo_queue)
        for eid in list(self._experiment_started_at_elapsed):
            if eid not in active_fifo or eid not in claimed_owners:
                self._experiment_started_at_elapsed.pop(eid, None)
        for cid in claimed_owners:
            if cid in active_fifo:
                self._experiment_started_at_elapsed.setdefault(cid, now_elapsed)
        for cid in list(self.fifo_queue):
            try:
                item = self.workflow.exploration_pool.get(cid)
            except FileNotFoundError:
                continue
            if item.status not in _ACTIVE_EVAL_STATUSES:
                continue
            owner = claimed_owners.get(cid)
            if owner is not None and item.status == "queued_for_experiment":
                self.workflow.exploration_pool.update(
                    cid,
                    status="experimenting",
                    experimenter_name=owner,
                )
                changed = True
            elif owner is None:
                self._experiment_started_at_elapsed.pop(cid, None)
                if item.status == "experimenting":
                    self.workflow.exploration_pool.update(
                        cid,
                        status="queued_for_experiment",
                    )
                    changed = True
        return changed

    def _sync_queue_experimenting_statuses(self) -> None:
        """Align queued item statuses in `ExplorationPool` with live Experimenter worker claims."""
        if self._sync_queue_experimenting_statuses_db():
            self.workflow.request_report_refresh()

    def _claimed_by_other_workers(self, worker_index: int) -> set[str]:
        claimed: set[str] = set()
        for other_idx, slot in tuple(self._slots.items()):
            if other_idx == worker_index:
                continue
            if slot.claimed_ids:
                if self._worker_has_active_claim(other_idx):
                    claimed.update(slot.claimed_ids)
                else:
                    slot.claimed_ids.clear()
            if slot.turn_claimed_ids:
                if slot.turn_active:
                    claimed.update(slot.turn_claimed_ids)
                else:
                    slot.turn_claimed_ids.clear()
        return claimed

    def _has_unclaimed_queued_items(self) -> bool:
        claimed: set[str] = set()
        for slot in tuple(self._slots.values()):
            if slot.claimed_ids and self._worker_has_active_claim(slot.worker_index):
                claimed.update(slot.claimed_ids)
            if slot.turn_claimed_ids and slot.turn_active:
                claimed.update(slot.turn_claimed_ids)
        return any(cid not in claimed for cid in self.fifo_queue)

    def _claim_owner_for_candidate(self, candidate_id: str) -> str:
        for slot in tuple(self._slots.values()):
            if candidate_id in slot.claimed_ids and self._worker_has_active_claim(
                slot.worker_index
            ):
                return _logical_seat_name(slot.seat_name)
            if candidate_id in slot.turn_claimed_ids and slot.turn_active:
                return _logical_seat_name(slot.seat_name)
        return ""

    def snapshot_claims(self) -> dict[str, list[str]]:
        """Return `{logical_seat: sorted_candidate_ids}` for persisted Experimenter claims."""
        active_fifo = set(self.fifo_queue)
        claims: dict[str, list[str]] = {}
        for _w_idx, slot in sorted(self._slots.items()):
            live_cids = sorted(cid for cid in slot.claimed_ids if cid in active_fifo)
            if not live_cids:
                continue
            claims[_logical_seat_name(slot.seat_name)] = live_cids
        return claims

    def claim_candidates(
        self,
        seat_name: str,
        candidate_ids: Sequence[str],
    ) -> dict[str, object]:
        """Atomically claim queued candidate IDs for `seat_name` and persist ownership."""
        logical_seat = _logical_seat_name(seat_name)
        w_idx = self._worker_index_for_seat(seat_name)
        if w_idx is None:
            return {
                "owner": logical_seat,
                "claimed": [],
                "already_claimed_by": {},
                "not_queued": [str(raw).strip().lstrip("#") for raw in candidate_ids],
            }
        slot = self._slot(w_idx)
        active_fifo = set(self.fifo_queue)
        claimed: list[str] = []
        already_claimed_by: dict[str, str] = {}
        not_queued: list[str] = []
        seen: set[str] = set()
        for raw in candidate_ids:
            cid = str(raw).strip().lstrip("#")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            if cid not in active_fifo:
                not_queued.append(cid)
                continue
            owner = self._claim_owner_for_candidate(cid)
            if owner and owner != logical_seat:
                already_claimed_by[cid] = owner
                continue
            slot.claimed_ids.add(cid)
            slot.turn_claimed_ids.add(cid)
            claimed.append(cid)
        if claimed:
            self._sync_queue_experimenting_statuses()
            self.workflow.save_checkpoint()
        return {
            "owner": logical_seat,
            "claimed": claimed,
            "already_claimed_by": already_claimed_by,
            "not_queued": not_queued,
        }

    def claimed_candidate_ids_for_seat(self, seat_name: str) -> tuple[str, ...]:
        """Return candidate IDs currently claimed or monitored by `seat_name`'s worker slot."""
        w_idx = self._worker_index_for_seat(seat_name)
        if w_idx is None or (slot := self._slots.get(w_idx)) is None:
            return ()
        combined = slot.claimed_ids | slot.turn_claimed_ids
        return tuple(sorted(cid for cid in combined if cid in self.fifo_queue))

    def first_unclaimed_candidate_id(self, seat_name: str) -> str | None:
        """Return the first queued candidate not claimed by another Experimenter seat."""
        w_idx = self._worker_index_for_seat(seat_name)
        claimed_by_others = self._claimed_by_other_workers(w_idx) if w_idx is not None else set()
        return next((cid for cid in self.fifo_queue if cid not in claimed_by_others), None)

    async def wait_until_measured(self, exploration_id: str) -> None:
        """Zero-token wait until `exploration_id` leaves `queued_for_experiment`/`experimenting`."""
        eid = exploration_id.strip().lstrip("#")
        event = self.item_events.setdefault(eid, asyncio.Event())
        while not self.workflow.should_stop_execution():
            try:
                if self.workflow.exploration_pool.get(eid).status not in _ACTIVE_EVAL_STATUSES:
                    return
            except FileNotFoundError:
                return
            event.clear()
            await self.workflow.wait_for_first_signal(
                event.wait(),
                self.workflow.stop_requested.wait(),
                self.workflow.task.wait_for_stop(),
            )

    def list_queue(self, *, observer_seat: str | None = None) -> list[dict[str, object]]:
        """Return full queue view across all queued and in-progress candidates."""
        if observer_seat is not None and (
            (w_idx := self._worker_index_for_seat(observer_seat)) is not None
        ):
            self._slot(w_idx).observed_epoch = self._queue_epoch
        items = self.workflow.exploration_pool.list()
        by_id = {it.exploration_id: it for it in items if it.exploration_id}
        self.fifo_queue = deque(
            eid
            for eid in self.fifo_queue
            if eid in by_id and by_id[eid].status in _ACTIVE_EVAL_STATUSES
        )
        ordered = list(self.fifo_queue) + [
            it.exploration_id
            for it in items
            if it.exploration_id
            and it.status in _ACTIVE_EVAL_STATUSES
            and it.exploration_id not in self.fifo_queue
        ]
        entries: list[dict[str, object]] = []
        now_elapsed = float(self.workflow.task.elapsed_seconds)
        baseline_duration_sec: int | None = None
        if (base_item := by_id.get(BASELINE_ID)) is not None:
            if (
                base_item.experiment_duration_seconds is not None
                and base_item.experiment_duration_seconds > 0
            ):
                baseline_duration_sec = int(base_item.experiment_duration_seconds)
            else:
                base_runs = [
                    round(r.elapsed_seconds)
                    for r in base_item.experiment_results
                    if r.elapsed_seconds is not None and r.elapsed_seconds > 0
                ]
                if base_runs:
                    baseline_duration_sec = max(base_runs)
        for eid in ordered:
            item = by_id[eid]
            item_dir = self.workflow.exploration_pool.item_directory(eid).resolve()
            declared_est = (
                int(item.expected_duration_seconds)
                if (
                    item.expected_duration_seconds is not None
                    and item.expected_duration_seconds > 0
                )
                else None
            )
            if item.estimated_seconds is not None:
                est_sec: int | None = int(item.estimated_seconds)
            elif eid != BASELINE_ID and baseline_duration_sec is not None:
                est_sec = (
                    max(baseline_duration_sec, declared_est)
                    if declared_est is not None
                    else baseline_duration_sec
                )
            else:
                est_sec = declared_est
            started_at = self._experiment_started_at_elapsed.get(eid)
            if started_at is None and item.active_work_started_at_seconds is not None:
                started_at = float(item.active_work_started_at_seconds)
            elapsed_sec = (
                max(0, round(now_elapsed - float(started_at))) if started_at is not None else None
            )
            entries.append(
                {
                    "candidate_id": eid,
                    "name": item.name,
                    "status": item.status,
                    "claimed_by": self._claim_owner_for_candidate(eid),
                    "requested_label": self.queued_modes.get(eid, "full"),
                    "estimated_seconds": est_sec,
                    "elapsed_seconds": elapsed_sec,
                    "overdue": bool(
                        item.status == "experimenting"
                        and est_sec is not None
                        and elapsed_sec is not None
                        and elapsed_sec > est_sec
                    ),
                    "parents": list(item.parent_exploration_ids),
                    "author": item.explorer_name or "",
                    "code_workspace_path": item.code_workspace_path or "",
                    "item_directory": str(item_dir),
                    "artifacts_directory": str((item_dir / "artifacts").resolve()),
                    "record_path": str((item_dir / item.exploration_record_path).resolve()),
                    "experiment_spec": item.experiment_spec or "",
                    "target_metrics": [tm.model_dump(mode="json") for tm in item.target_metrics],
                }
            )
        return entries

    def record_result(
        self,
        record: ExperimentResultRecord,
        *,
        experimenter_name: str,
        experimenter_model: str | None = None,
    ) -> dict[str, object]:
        """Persist pure objective `ExperimentResultRecord` via `ExplorationPool` and wake Explorer immediately."""
        cid = record.candidate_id.strip().lstrip("#")
        item = self.workflow.exploration_pool.get(cid, viewer="experimenter")
        (self.workflow.exploration_pool.item_directory(cid) / "artifacts").mkdir(
            parents=True, exist_ok=True
        )

        # Stage 1: Validate hidden holdout paths strictly inside isolated `private_eval_dir()` and
        # persist the canonical `ExperimentResultRecord` into SQLite `experiment_results`
        # (where `for_viewer("explorer")` strips `hidden_detail_paths` automatically).
        private_root = self.private_eval_dir()
        cleaned_hidden: list[str] = []
        for raw in record.hidden_detail_paths:
            if not (text := raw.strip()):
                continue
            cand = Path(text).expanduser()
            if cand.is_absolute():
                resolved = cand.resolve()
            else:
                norm_parts = [
                    part
                    for part in posixpath.normpath(text.replace("\\", "/")).split("/")
                    if part and part != "."
                ]
                low_parts = [part.lower() for part in norm_parts]
                if (
                    len(low_parts) >= 2
                    and low_parts[0] == "runtime"
                    and low_parts[1] == "private_eval"
                ):
                    rel_tail = Path(*norm_parts[2:]) if len(norm_parts) > 2 else Path(".")
                    resolved = (private_root / rel_tail).resolve()
                elif low_parts and low_parts[0] == "private_eval":
                    rel_tail = Path(*norm_parts[1:]) if len(norm_parts) > 1 else Path(".")
                    resolved = (private_root / rel_tail).resolve()
                else:
                    resolved = (private_root / cand).resolve()
            if not resolved.is_relative_to(private_root):
                raise ValueError(
                    f"`hidden_detail_paths` entry {raw!r} must lie in `{private_root}`."
                )
            cleaned_hidden.append(str(resolved))

        submitted_by = record.submitted_by.strip() or experimenter_name
        submitted_at = record.submitted_at.strip() or datetime.now(UTC).isoformat(
            timespec="seconds"
        )
        normalized_record = record.model_copy(
            update={
                "candidate_id": cid,
                "hidden_detail_paths": cleaned_hidden,
                "submitted_by": submitted_by,
                "submitted_at": submitted_at,
            }
        )
        if cleaned_hidden:
            private_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with (private_root / "results.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(normalized_record.model_dump_json() + "\n")

        # Stage 2: Merge metrics and Explorer-safe multi-label summaries inside ONE atomic
        # SQLite transaction so concurrent multi-seat writes to distinct labels never clobber.
        baseline_cond_meta: dict[tuple[str, str], tuple[str, Any]] = {}
        baseline_name_meta: dict[str, tuple[str, Any]] = {}
        with suppress(FileNotFoundError):
            for tm in self.workflow.exploration_pool.get(BASELINE_ID).target_metrics:
                meta = (tm.unit, tm.direction)
                baseline_name_meta[tm.metric] = meta
                if tm.condition:
                    baseline_cond_meta[tm.condition.strip().lower(), tm.metric] = meta

        all_checks_ok = all(normalized_record.checks.values()) if normalized_record.checks else True
        public_artifacts = [p.strip() for p in normalized_record.artifacts if p.strip()]
        evidence = public_artifacts[0] if public_artifacts else str(self.worker_dir(submitted_by))
        summary_line = " ".join(normalized_record.summary.split()) or (
            f"[{normalized_record.label}] "
            + (
                ", ".join(f"{k}={v:g}" for k, v in normalized_record.metrics.items())
                if normalized_record.metrics
                else ("checks passed" if all_checks_ok else "checks failed")
            )
        )
        elapsed_snapshot = round(self.workflow.task.elapsed_seconds, 3)
        workspace_fingerprint = (
            compute_workspace_fingerprint(Path(item.code_workspace_path))
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else None
        )

        def _merge_in_transaction(
            current_item: Any,
            all_records: list[ExperimentResultRecord],
        ) -> dict[str, Any]:
            cond_meta = dict(baseline_cond_meta)
            name_meta = dict(baseline_name_meta)
            for tm in current_item.target_metrics:
                meta = (tm.unit, tm.direction)
                name_meta[tm.metric] = meta
                if tm.condition:
                    cond_meta[tm.condition.strip().lower(), tm.metric] = meta
            merged = {(m.condition, m.metric): m for m in current_item.measurements}
            label_lower = normalized_record.label.strip().lower()
            is_diagnostic_label = any(
                label_lower.startswith(prefix) for prefix in _DIAGNOSTIC_LABEL_PREFIXES
            )
            metric_status: Literal["valid", "reference"] = (
                "valid"
                if (
                    all_checks_ok
                    and not is_diagnostic_label
                    and not normalized_record.early_stopped
                )
                else "reference"
            )
            for name, val in normalized_record.metrics.items():
                meta_hit = cond_meta.get((label_lower, name)) or name_meta.get(name)
                if meta_hit is not None:
                    unit, direction = meta_hit
                else:
                    unit, direction = ("score", _infer_metric_direction(name))
                merged[normalized_record.label, name] = ExperimentMetricResult(
                    condition=normalized_record.label,
                    metric=name,
                    unit=unit or "score",
                    direction=direction,
                    status=metric_status,
                    value=val,
                    evidence=evidence,
                )
            explorer_blocks = [format_explorer_result_block(r) for r in all_records]
            updates: dict[str, Any] = {
                "experiment_result": "\n\n".join(explorer_blocks),
                "experiment_summary": summary_line[:240],
                "measurements": list(merged.values()),
                "experimenter_name": submitted_by,
                "experimenter_model": experimenter_model,
                "measured_at_seconds": elapsed_snapshot,
            }
            if (
                normalized_record.elapsed_seconds is not None
                and normalized_record.elapsed_seconds >= 0
            ):
                updates["experiment_duration_seconds"] = max(
                    1, round(normalized_record.elapsed_seconds)
                )
            elif (
                started_at := self._experiment_started_at_elapsed.get(cid)
            ) is not None and elapsed_snapshot >= started_at:
                updates["experiment_duration_seconds"] = max(
                    1, round(elapsed_snapshot - started_at)
                )
            if workspace_fingerprint is not None:
                updates["verified_workspace_fingerprint"] = workspace_fingerprint
            if current_item.status in _ACTIVE_EVAL_STATUSES:
                updates["status"] = "exploring" if current_item.direction_committed else "selecting"
            return updates

        self.workflow.exploration_pool.append_experiment_results(
            normalized_record,
            transition_to_exploring=True,
            extra_updates_fn=_merge_in_transaction,
        )
        self.remove_from_queue(cid)
        self.workflow.request_report_refresh()
        self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        return {
            "candidate_id": cid,
            "label": normalized_record.label,
            "metrics_recorded": len(normalized_record.metrics),
            "checks_recorded": len(normalized_record.checks),
            "hidden_details_stored": len(cleaned_hidden),
        }

    def return_experiment(
        self,
        exploration_id: str,
        *,
        reason: str,
        experimenter_name: str,
    ) -> dict[str, object]:
        """Return a crashing/unrunnable candidate (including greenfield `#0`) to its `Explorer` immediately."""
        eid = exploration_id.strip().lstrip("#")
        if not (cleaned := " ".join(reason.split())):
            raise ValueError("`reason` must describe the observed failure factually.")
        item = self.workflow.exploration_pool.get(eid)
        if item.status not in _ACTIVE_EVAL_STATUSES:
            raise ValueError(f"Candidate `#{eid}` is `{item.status}`, not awaiting evaluation.")
        restore_status = "exploring" if item.direction_committed else "selecting"
        self.workflow.exploration_pool.update(
            eid,
            status=restore_status,
            experiment_result=None,
            experiment_summary=cleaned[:240],
            experimenter_name=experimenter_name,
        )
        self.remove_from_queue(eid)
        self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        return {"candidate_id": eid, "returned": True, "reason": cleaned}

    def schedule_checkin(
        self,
        seat_name: str,
        *,
        wake_after_seconds: float,
        note: str = "",
        candidate_ids: Sequence[str] | None = None,
        estimated_seconds_by_candidate: Mapping[str, int] | None = None,
        watch_pids: Sequence[int] | None = None,
        watch_paths: Sequence[str] | None = None,
        watch_done_paths: Sequence[str] | None = None,
    ) -> dict[str, object]:
        """Schedule (or clear when `<= 0`) this logical seat's simple periodic check-in timer."""
        logical_seat = _logical_seat_name(seat_name)
        w_idx = self._worker_index_for_seat(seat_name)
        updated_estimates: dict[str, int] = {}
        if estimated_seconds_by_candidate:
            active_fifo = set(self.fifo_queue)
            for raw_cid, raw_sec in estimated_seconds_by_candidate.items():
                cid = str(raw_cid).strip().lstrip("#")
                if not cid or cid not in active_fifo or isinstance(raw_sec, bool):
                    continue
                try:
                    sec = int(raw_sec)
                except (TypeError, ValueError):
                    continue
                if sec > 0:
                    with suppress(FileNotFoundError):
                        self.workflow.exploration_pool.update(cid, estimated_seconds=sec)
                        updated_estimates[cid] = sec
        if wake_after_seconds <= 0:
            self._checkin_timers.pop(logical_seat, None)
            self.workflow.checkpoint.experimenter_checkins.pop(logical_seat, None)
            if w_idx is not None and (slot := self._slots.get(w_idx)) is not None:
                slot.explicit_checkin_ids = None
            self._sync_queue_experimenting_statuses()
            self.workflow.save_checkpoint()
            return {"seat": logical_seat, "scheduled": False}
        seconds, cleaned = max(1.0, float(wake_after_seconds)), note.strip()
        observed_epoch = (
            self._slots[w_idx].observed_epoch
            if (w_idx is not None and w_idx in self._slots)
            else self._queue_epoch
        )
        clean_pids = tuple(
            dict.fromkeys(
                int(p)
                for p in (watch_pids or ())
                if not isinstance(p, bool) and isinstance(p, int) and p > 1
            )
        )
        worker_root = self.worker_dir(seat_name)
        resolved_watch_paths: list[Path] = []
        for raw in watch_paths or ():
            if not isinstance(raw, str) or not (stripped := raw.strip()):
                continue
            cand = Path(stripped).expanduser()
            resolved_watch_paths.append(
                cand.resolve() if cand.is_absolute() else (worker_root / cand).resolve()
            )
        clean_path_objs = tuple(dict.fromkeys(resolved_watch_paths))
        clean_paths = tuple((p, _path_mtime_or_none(p)) for p in clean_path_objs)
        resolved_done_paths: list[Path] = []
        for raw in watch_done_paths or ():
            if not isinstance(raw, str) or not (stripped := raw.strip()):
                continue
            cand = Path(stripped).expanduser()
            resolved_done_paths.append(
                cand.resolve() if cand.is_absolute() else (worker_root / cand).resolve()
            )
        clean_done_path_objs = tuple(dict.fromkeys(resolved_done_paths))
        clean_done_paths = tuple((p, _path_sentinel_sig_or_none(p)) for p in clean_done_path_objs)
        now_mono = time.monotonic()
        self._checkin_timers[logical_seat] = _CheckinTimer(
            now_mono + seconds,
            cleaned,
            observed_epoch,
            scheduled_at_monotonic=now_mono,
            watch_pids=clean_pids,
            watch_paths=clean_paths,
            watch_done_paths=clean_done_paths,
        )
        if w_idx is not None:
            slot = self._slot(w_idx)
            active_fifo = set(self.fifo_queue)
            claimed_by_others = self._claimed_by_other_workers(w_idx)
            if candidate_ids is not None:
                explicit_ids = {
                    clean
                    for raw in candidate_ids
                    if (clean := str(raw).strip().lstrip("#")) in active_fifo
                    and clean not in claimed_by_others
                }
                slot.explicit_checkin_ids = explicit_ids
                slot.claimed_ids = set(explicit_ids)
            else:
                slot.explicit_checkin_ids = None
                inferred = {
                    cid
                    for cid in re.findall(r"#([A-Za-z0-9_-]+)", cleaned)
                    if cid in active_fifo and cid not in claimed_by_others
                }
                if inferred:
                    slot.claimed_ids.update(inferred)
            self._sync_queue_experimenting_statuses()
        self.workflow.checkpoint.experimenter_checkins[logical_seat] = cleaned or "background run"
        self.workflow.save_checkpoint()
        result: dict[str, object] = {
            "seat": logical_seat,
            "scheduled": True,
            "wake_after_seconds": round(seconds, 1),
            "note": cleaned,
        }
        if updated_estimates:
            result["updated_estimates"] = updated_estimates
        if clean_pids:
            result["watch_pids"] = list(clean_pids)
        if clean_path_objs:
            result["watch_paths"] = [str(p) for p in clean_path_objs]
        if clean_done_path_objs:
            result["watch_done_paths"] = [str(p) for p in clean_done_path_objs]
        return result

    def has_pending_checkin(self, seat_name: str) -> bool:
        """Return `True` when `seat_name`'s logical seat has an active background check-in timer."""
        return _logical_seat_name(seat_name) in self._checkin_timers

    def checkin_note(self, seat_name: str) -> str:
        """Return any active background check-in note for `seat_name`'s logical seat."""
        logical = _logical_seat_name(seat_name)
        if (timer := self._checkin_timers.get(logical)) is not None:
            return timer.note or "background run"
        return self.workflow.checkpoint.experimenter_checkins.get(logical, "")

    # ------------------------------------------------------------------
    # Worker pool loop, checkpointing, rotation, and quota failover
    # ------------------------------------------------------------------

    def ensure_saved_slot_names(self, max_workers: int) -> bool:
        """Populate default logical seat names for authorized slots `0..max_workers-1`."""
        changed = False
        for idx in range(max(0, int(max_workers))):
            slot = self._slot(idx)
            if not slot.saved_agent_name:
                slot.saved_agent_name = self._seat_name(idx)
                changed = True
        return changed

    def ensure_worker_capacity(self, max_workers: int) -> bool:
        """Ensure worker coroutines exist for `0..max_workers-1`; return `True` if seat names grew."""
        scaled_up = self.ensure_saved_slot_names(max_workers)
        if (workspace_id := self.workflow.active_pool_workspace_id) is None:
            return scaled_up
        for idx in range(max(0, int(max_workers))):
            slot = self._slot(idx)
            if slot.task is None or slot.task.done():
                slot.task = self.workflow.spawn_pool_worker_task(
                    self.run_experimenter_worker(idx, workspace_id)
                )
        return scaled_up

    def clear_worker_tasks(self) -> tuple[asyncio.Task[None], ...]:
        """Detach and return tracked worker task handles on workflow exit."""
        tasks = tuple(slot.task for slot in self._slots.values() if slot.task is not None)
        for slot in self._slots.values():
            slot.task = None
        return tasks

    def active_slot_agent_names(self) -> list[str]:
        """Return ordered seat names for active or saved Experimenter slots."""
        max_exp = self.workflow.authorized_experimenter_slots()
        count = max(max_exp, (max(self._slots) + 1) if self._slots else 0)
        names: list[str] = []
        for idx in range(count):
            slot = self._slots.get(idx)
            if slot is not None and slot.agent is not None and not slot.agent.state.is_terminal:
                names.append(slot.agent.agent_name)
            elif slot is not None and slot.saved_agent_name:
                names.append(slot.saved_agent_name)
            elif idx < max_exp:
                names.append(f"experimenter-{idx + 1}")
        return list(dict.fromkeys(names))

    def snapshot_agent_names(self) -> list[str]:
        """Serialize saved seat names for `checkpoint.json`."""
        return self.saved_agent_names

    def snapshot_queue(self) -> list[tuple[str, EvaluationMode]]:
        """Serialize queued `(candidate_id, label)` pairs for `checkpoint.json`."""
        return [(eid, self.queued_modes.get(eid, "full")) for eid in self.fifo_queue]

    def snapshot_checkins(self) -> dict[str, str]:
        """Serialize active background check-in notes for pause/resume continuity."""
        notes = dict(self.workflow.checkpoint.experimenter_checkins)
        for seat, timer in self._checkin_timers.items():
            notes[seat] = timer.note or "background run"
        return notes

    def restore_from_checkpoint(self) -> None:
        """Restore saved seat names, pending queue items, and any paused check-in notes."""
        ckpt = self.workflow.checkpoint
        for slot in self._slots.values():
            slot.saved_agent_name = ""
            slot.claimed_ids.clear()
            slot.turn_claimed_ids.clear()
            slot.explicit_checkin_ids = None
        for idx, name in enumerate(ckpt.experimenter_pool_agents):
            if name:
                self._slot(idx).saved_agent_name = name
        self.fifo_queue.clear()
        self.queued_modes.clear()
        pool_items = self.workflow.exploration_pool.list()
        active_ids = {
            it.exploration_id
            for it in pool_items
            if it.exploration_id and it.status in _ACTIVE_EVAL_STATUSES
        }
        for eid, mode in ckpt.queued_experiments:
            if eid in active_ids and eid not in self.fifo_queue:
                self.fifo_queue.append(eid)
                self.queued_modes[eid] = mode or "full"
                self.item_events.setdefault(eid, asyncio.Event())
        for eid in sorted(active_ids - set(self.fifo_queue)):
            self.fifo_queue.append(eid)
            self.queued_modes.setdefault(eid, "full")
            self.item_events.setdefault(eid, asyncio.Event())
        env_ready = bool(ckpt.experimenter_env_ready)
        if not env_ready:
            has_eval_history = bool(ckpt.baseline_settled) or any(
                it.status == "experimenting"
                or bool(it.experiment_results)
                or bool(it.measurements)
                or bool(it.experiment_result)
                for it in pool_items
            )
            workers_root = self.eval_workers_root()
            has_worker_files = workers_root.is_dir() and any(
                child.is_file()
                for seat_dir in workers_root.iterdir()
                if seat_dir.is_dir()
                for child in seat_dir.iterdir()
            )
            if has_eval_history or has_worker_files:
                env_ready = True
                ckpt.experimenter_env_ready = True
        self.env_ready = env_ready
        normalized_checkins: dict[str, str] = {}
        for seat, note in ckpt.experimenter_checkins.items():
            if seat:
                logical = _logical_seat_name(seat)
                normalized_checkins[logical] = note
                self._checkin_timers[logical] = _CheckinTimer(
                    time.monotonic(), note, self._queue_epoch
                )
        ckpt.experimenter_checkins = normalized_checkins
        active_fifo = set(self.fifo_queue)
        normalized_claims: dict[str, list[str]] = {}
        for seat, raw_cids in (ckpt.experimenter_claims or {}).items():
            if not seat or not raw_cids:
                continue
            logical = _logical_seat_name(seat)
            w_idx = self._worker_index_for_seat(logical)
            if w_idx is None:
                continue
            valid = sorted({str(c).strip().lstrip("#") for c in raw_cids} & active_fifo)
            if not valid:
                continue
            self._slot(w_idx).claimed_ids = set(valid)
            normalized_claims[logical] = valid
            if logical not in self._checkin_timers:
                note = f"Resumed with claimed candidate(s): {', '.join('#' + c for c in valid)}"
                self._checkin_timers[logical] = _CheckinTimer(
                    time.monotonic(), note, self._queue_epoch
                )
                ckpt.experimenter_checkins[logical] = note
        ckpt.experimenter_claims = normalized_claims

    async def run_experimenter_worker(self, worker_index: int, workspace_id: str) -> None:
        """Drive one `Experimenter` seat across `STUDY_ENVIRONMENT -> AWAIT_QUEUE <-> RUN_EXPERIMENT`."""
        state = (
            ExperimenterStep.STUDY_ENVIRONMENT
            if (worker_index == 0 and not self.env_ready)
            else ExperimenterStep.AWAIT_QUEUE
        )
        slot = self._slot(worker_index)
        agent: ExperimenterAgent | None = None
        fault_guard = MemberTurnFaultGuard()
        pending_checkin_note = ""
        suppressed_idle_signature: tuple[tuple[str, ...], int] | None = None
        slot.running = True
        try:
            await self._drive_experimenter_worker(
                slot=slot,
                workspace_id=workspace_id,
                initial_state=state,
                agent=agent,
                fault_guard=fault_guard,
                pending_checkin_note=pending_checkin_note,
                suppressed_idle_signature=suppressed_idle_signature,
            )
        finally:
            slot.running = False

    async def _drive_experimenter_worker(
        self,
        *,
        slot: ExperimenterSlot,
        workspace_id: str,
        initial_state: ExperimenterStep,
        agent: ExperimenterAgent | None,
        fault_guard: MemberTurnFaultGuard,
        pending_checkin_note: str,
        suppressed_idle_signature: tuple[tuple[str, ...], int] | None,
    ) -> None:
        worker_index = slot.worker_index
        state = initial_state
        fired_checkin: tuple[str, _CheckinTimer, str] | None = None
        while not self.workflow.should_stop_execution():
            slot.wake_event.clear()
            agent = slot.agent if slot.agent is not None else agent
            if agent is not None and (agent.agent_runtime.closed or agent.state.is_terminal):
                if slot.agent is agent:
                    slot.agent = None
                agent = None

            desired = self.workflow.authorized_experimenter_slots()
            seat_name = agent.agent_name if agent is not None else slot.seat_name
            if worker_index >= desired and state != ExperimenterStep.STUDY_ENVIRONMENT:
                if agent is not None and self.workflow.agent_scheduler.is_agent_over_quota(agent):
                    async with slot.lock:
                        if await self._retire_worker_if_over_quota(
                            worker_index, agent, preserve_seat=False
                        ):
                            agent = None
                await self._sleep_until_wake(worker_index, timeout=None)
                continue

            if state == ExperimenterStep.STUDY_ENVIRONMENT:
                if self.env_ready or self.study_in_progress:
                    state = ExperimenterStep.AWAIT_QUEUE
                    continue
                self.study_in_progress = True
                try:
                    agent = await self._ensure_worker_agent(worker_index, workspace_id, agent)
                    agent.reset_turn_tracking()
                    base = (
                        await asyncio.to_thread(self.workflow.exploration_pool.get, BASELINE_ID)
                        if self.workflow.has_baseline_item()
                        else None
                    )
                    prompt = await self._build_prompt(
                        agent,
                        "experimenter/study_framework.j2",
                        {
                            "baseline_registered": base is not None,
                            "baseline_workspace_path": base.code_workspace_path if base else None,
                            "baseline_experiment_spec": base.experiment_spec if base else None,
                        },
                        step=ExperimenterStep.STUDY_ENVIRONMENT,
                    )
                    ok, agent = await self._run_turn(
                        worker_index=worker_index,
                        agent=agent,
                        prompt=prompt,
                        step=ExperimenterStep.STUDY_ENVIRONMENT,
                        retry_prompt="Finish environment setup and call `complete_environment_study`.",
                        fault_guard=fault_guard,
                    )
                    if ok:
                        self.env_ready = True
                        EXPERIMENTER_STATE_GRAPH.validate_transition(
                            state, ExperimenterStep.AWAIT_QUEUE
                        )
                        state = ExperimenterStep.AWAIT_QUEUE
                        self.notify_queue()
                        self.workflow.explorers.wake_all()
                        if agent is not None:
                            agent = await self._rotate_worker_if_needed(worker_index, agent)
                finally:
                    self.study_in_progress = False
                    self.notify_queue()
                continue

            if state == ExperimenterStep.AWAIT_QUEUE:
                if worker_index > 0 and (not self.env_ready or self.study_in_progress):
                    await self._sleep_until_wake(worker_index, timeout=None)
                    continue
                if agent is not None and agent.needs_boundary_seat_account_switch():
                    await agent.apply_pending_seat_account_switch()

                queue_now = await asyncio.to_thread(self.list_queue)
                group = self.workflow.workgroups.workgroups_by_name.get(
                    EXPERIMENTERS_WORKGROUP_NAME
                )
                reserved = self.workflow.saved_workgroup_member_names(EXPERIMENTERS_WORKGROUP_NAME)
                has_inbox = bool(
                    (agent is not None and agent.inbox)
                    or (
                        group is not None
                        and group.has_saved_inbox_for(
                            seat_name,
                            role_prefix="experimenter",
                            extra_reserved_names=reserved,
                        )
                    )
                )
                logical_seat = _logical_seat_name(seat_name)
                timer, now = self._checkin_timers.get(logical_seat), time.monotonic()
                watch_reason = (
                    await asyncio.to_thread(_check_timer_watch_triggered, timer)
                    if timer is not None
                    else None
                )
                timer_due = timer is not None and (
                    now >= timer.wake_at_monotonic or watch_reason is not None
                )
                claimed_by_others = self._claimed_by_other_workers(worker_index)
                unclaimed_ids = [
                    str(entry["candidate_id"])
                    for entry in queue_now
                    if str(entry["candidate_id"]) not in claimed_by_others
                ]
                unclaimed_for_timer = [cid for cid in unclaimed_ids if cid not in slot.claimed_ids]
                has_idle_peer = desired > 1 and self._has_idle_peer_worker(worker_index, desired)
                new_queue_debounce_rem: float | None = None
                if timer is None:
                    new_queue = bool(unclaimed_ids) and (
                        suppressed_idle_signature != (tuple(unclaimed_ids), self._queue_epoch)
                    )
                else:
                    raw_new_queue = (
                        not has_idle_peer
                        and bool(unclaimed_for_timer)
                        and self._queue_epoch > timer.queue_epoch_at_schedule
                    )
                    if raw_new_queue and slot.claimed_ids:
                        debounce_rem = (
                            timer.scheduled_at_monotonic + _NEW_QUEUE_DEBOUNCE_SECONDS
                        ) - now
                        if debounce_rem > 0:
                            new_queue = False
                            new_queue_debounce_rem = debounce_rem
                        else:
                            new_queue = True
                    else:
                        new_queue = raw_new_queue
                if timer_due or has_inbox or new_queue:
                    pending_checkin_note = ""
                    fired_checkin = None
                    if timer_due and timer is not None:
                        pending_checkin_note = (
                            f"{watch_reason} {timer.note}".strip() if watch_reason else timer.note
                        )
                        saved_note = (
                            self.workflow.checkpoint.experimenter_checkins.get(logical_seat)
                            or timer.note
                            or "background run"
                        )
                        # Keep the fired timer/note in `_checkin_timers` and checkpoint until
                        # `_run_turn` completes with `ok=True` so faults, kicks, quota failover,
                        # or pause/resume never wipe running background claims.
                        fired_checkin = (logical_seat, timer, saved_note)
                    claim_pool = unclaimed_for_timer if timer is not None else unclaimed_ids
                    if claim_pool and (new_queue or (timer is None and not has_idle_peer)):
                        to_claim = claim_pool[:1] if desired > 1 else claim_pool
                        slot.turn_claimed_ids = set(to_claim)
                    else:
                        slot.turn_claimed_ids.clear()
                    slot.turn_active = True
                    if await asyncio.to_thread(self._sync_queue_experimenting_statuses_db):
                        self.workflow.request_report_refresh()
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.RUN_EXPERIMENT
                    )
                    state = ExperimenterStep.RUN_EXPERIMENT
                    continue

                if agent is not None:
                    if timer is None:
                        agent.reset_turn_tracking()
                    await agent.set_state(
                        AgentState.WAITING if timer is not None else AgentState.SLEEPING
                    )
                    self.workflow.publish_agent_states()
                sleep_timeout: float | None = None
                if timer is not None:
                    rem = max(0.5, timer.wake_at_monotonic - now)
                    if new_queue_debounce_rem is not None:
                        rem = min(rem, max(0.5, new_queue_debounce_rem))
                    has_watches = bool(
                        timer.watch_pids or timer.watch_paths or timer.watch_done_paths
                    )
                    sleep_timeout = min(5.0, rem) if has_watches else rem
                await self._sleep_until_wake(worker_index, timeout=sleep_timeout)
                continue

            slot.turn_active = True
            slot.explicit_checkin_ids = None
            turn_succeeded = False
            try:
                agent = await self._ensure_worker_agent(worker_index, workspace_id, agent)
                turn_epoch = self._queue_epoch
                slot.observed_epoch = turn_epoch
                queue_snapshot = await asyncio.to_thread(self.list_queue)
                active_queue_ids = {str(e["candidate_id"]) for e in queue_snapshot}
                claimed_for_turn = sorted(
                    (slot.claimed_ids | slot.turn_claimed_ids) & active_queue_ids
                )
                first_unclaimed = next(
                    (
                        str(e["candidate_id"])
                        for e in queue_snapshot
                        if not str(e.get("claimed_by") or "").strip()
                    ),
                    None,
                )
                fallback_ids = (
                    tuple(claimed_for_turn)
                    if claimed_for_turn
                    else ((first_unclaimed,) if first_unclaimed is not None else ())
                )
                agent.reset_turn_tracking(fallback_candidate_ids=fallback_ids)
                comparison_catalog = await asyncio.to_thread(
                    self.workflow.comparison_catalog_summary
                )
                prompt = await self._build_prompt(
                    agent,
                    "experimenter/run_experiment.j2",
                    {
                        "queue_entries": queue_snapshot,
                        "checkin_note": pending_checkin_note,
                        "comparison_catalog": comparison_catalog,
                    },
                    step=ExperimenterStep.RUN_EXPERIMENT,
                )
                pending_checkin_note = ""
                ok, agent = await self._run_turn(
                    worker_index=worker_index,
                    agent=agent,
                    prompt=prompt,
                    step=ExperimenterStep.RUN_EXPERIMENT,
                    retry_prompt="Call `submit_result`, `schedule_checkin`, or `return_experiment`.",
                    fault_guard=fault_guard,
                )
                turn_succeeded = ok
                active_seat = _logical_seat_name(
                    agent.agent_name if agent is not None else slot.seat_name
                )
                if ok:
                    if fired_checkin is not None:
                        fired_seat, fired_timer, _ = fired_checkin
                        if self._checkin_timers.get(fired_seat) is fired_timer:
                            self._checkin_timers.pop(fired_seat, None)
                            self.workflow.checkpoint.experimenter_checkins.pop(fired_seat, None)
                            self.workflow.save_checkpoint()
                    active_timer = self._checkin_timers.get(active_seat)
                    if (
                        active_timer is not None
                        and active_timer.queue_epoch_at_schedule < slot.observed_epoch
                    ):
                        active_timer.queue_epoch_at_schedule = slot.observed_epoch
                    if (
                        active_timer is None
                        and agent is not None
                        and not agent.made_progress_in_turn
                    ):
                        rem_others = self._claimed_by_other_workers(worker_index)
                        rem_queue = await asyncio.to_thread(self.list_queue)
                        rem_unclaimed = tuple(
                            str(e["candidate_id"])
                            for e in rem_queue
                            if str(e["candidate_id"]) not in rem_others
                        )
                        suppressed_idle_signature = (
                            (rem_unclaimed, self._queue_epoch) if rem_unclaimed else None
                        )
                    else:
                        suppressed_idle_signature = None
                    if agent is not None:
                        agent = await self._rotate_worker_if_needed(worker_index, agent)
                else:
                    suppressed_idle_signature = None
            finally:
                slot.turn_active = False
                turn_claimed = set(slot.turn_claimed_ids)
                slot.turn_claimed_ids.clear()
                explicit_checkin = slot.explicit_checkin_ids
                slot.explicit_checkin_ids = None
                cur_seat = _logical_seat_name(
                    agent.agent_name if agent is not None else slot.seat_name
                )
                if not turn_succeeded and fired_checkin is not None:
                    fired_seat, fired_timer, fired_note = fired_checkin
                    restore_seat = cur_seat or fired_seat
                    if restore_seat not in self._checkin_timers:
                        self._checkin_timers[restore_seat] = fired_timer
                        self.workflow.checkpoint.experimenter_checkins[restore_seat] = fired_note
                fired_checkin = None
                if cur_seat not in self._checkin_timers:
                    slot.claimed_ids.clear()
                else:
                    active_fifo = set(self.fifo_queue)
                    existing_bg = slot.claimed_ids & active_fifo
                    if explicit_checkin is not None:
                        slot.claimed_ids = explicit_checkin & active_fifo
                    elif turn_succeeded:
                        slot.claimed_ids = (existing_bg | turn_claimed) & active_fifo
                    else:
                        slot.claimed_ids = existing_bg
                if await asyncio.to_thread(self._sync_queue_experimenting_statuses_db):
                    self.workflow.request_report_refresh()
                if agent is not None:
                    agent.reset_turn_tracking()
                if self.fifo_queue and (
                    cur_seat not in self._checkin_timers or self._has_unclaimed_queued_items()
                ):
                    self.notify_queue()
            EXPERIMENTER_STATE_GRAPH.validate_transition(state, ExperimenterStep.AWAIT_QUEUE)
            state = ExperimenterStep.AWAIT_QUEUE

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire idle over-quota `Experimenter` workers and release scheduler capacity."""
        desired = self.workflow.authorized_experimenter_slots()
        retired_any = False
        ordered = sorted(
            (
                (slot.worker_index, slot)
                for slot in tuple(self._slots.values())
                if slot.agent is not None
            ),
            key=lambda pair: (pair[0] < desired, -pair[0]),
        )
        for w_idx, slot in ordered:
            current = slot.agent
            if current is None:
                continue
            if current.agent_runtime.closed or current.state.is_terminal:
                slot.agent = None
                continue
            if (
                not self.workflow.agent_scheduler.is_agent_over_quota(current)
                or current.foreground_turn_lock.locked()
                or current.agent_runtime.turn_active
            ):
                continue
            async with slot.lock:
                if slot.agent is current and await self._retire_worker_if_over_quota(
                    w_idx, current, preserve_seat=(w_idx < desired)
                ):
                    retired_any = True
        if self._trim_unspawned_over_quota_saved_names(desired):
            retired_any = True
        if retired_any:
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
        self.notify_queue()

    # ------------------------------------------------------------------
    # Internal turn execution, seat handoff, and quota failover
    # ------------------------------------------------------------------

    def _seat_name(self, worker_index: int) -> str:
        slot = self._slots.get(worker_index)
        if slot is not None and slot.saved_agent_name:
            return slot.saved_agent_name
        return f"experimenter-{worker_index + 1}"

    def _set_worker_saved_agent_name(self, worker_index: int, agent_name: str) -> None:
        self._slot(worker_index).saved_agent_name = agent_name

    def _trim_unspawned_over_quota_saved_names(self, desired_workers: int) -> bool:
        trimmed = False
        for w_idx in sorted(self._slots, reverse=True):
            if w_idx < desired_workers:
                continue
            slot = self._slots[w_idx]
            live = slot.agent
            if (
                live is not None and not live.agent_runtime.closed and not live.state.is_terminal
            ) or not (saved := slot.saved_agent_name):
                continue
            slot.saved_agent_name = ""
            archive_unspawned_member_retirement(self.workflow, EXPERIMENTERS_WORKGROUP_NAME, saved)
            trimmed = True
        return trimmed

    async def _build_prompt(
        self,
        agent: ExperimenterAgent,
        template: str,
        extra: dict[str, object],
        *,
        step: ExperimenterStep,
    ) -> str:
        wf = self.workflow
        user_hdr = wf.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
        )
        reanchor_due, compaction_due = agent.reanchor_due, agent.compaction_reanchor_due
        agent.dispatched_step_turns += 1
        reanchor = [
            wf.operator_intent_path,
            *resolve_principle_paths(("eval", "oversight", "code_style", "ui_copy")),
        ]
        if wf.reference_landmarks_path.is_file():
            reanchor.insert(1, wf.reference_landmarks_path)
        wdir = self.worker_dir(agent.agent_name)
        base_ctx: dict[str, object] = {
            "eval_worker_dir": wdir,
            "eval_workers_root": self.eval_workers_root(),
            "private_eval_dir": self.private_eval_dir(),
            "peer_experimenters": self.peer_worker_dirs(agent.agent_name),
            "is_greenfield": wf.is_greenfield_task(),
            "compaction_reanchor_due": compaction_due,
            "principle_reanchor_paths": reanchor,
            **extra,
        }
        body = wf.render_role_prompt(template, base_ctx)
        return await asyncio.to_thread(
            append_working_register_reminder,
            merge_prompts([user_hdr, body]),
            wf.session_directory,
            active_step=str(step),
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=reanchor_due,
            active_workspace=wdir,
            default_topics=("eval", "oversight", "code_style", "ui_copy"),
        )

    async def _sleep_until_wake(self, worker_index: int, *, timeout: float | None) -> None:
        waiters = [
            self._worker_wake_event(worker_index).wait(),
            self.workflow.stop_requested.wait(),
            self.workflow.task.wait_for_stop(),
        ]
        if timeout is not None:
            waiters.append(asyncio.sleep(timeout))
        await self.workflow.wait_for_first_signal(*waiters)

    async def _run_turn(
        self,
        *,
        worker_index: int,
        agent: ExperimenterAgent,
        prompt: str,
        step: ExperimenterStep,
        retry_prompt: str,
        fault_guard: MemberTurnFaultGuard,
    ) -> tuple[bool, ExperimenterAgent | None]:
        expected = EXPERIMENTER_STATE_GRAPH.get(step).expected_tool_calls()
        try:
            submitted = await agent.request_submission(prompt, expected, retry_prompt=retry_prompt)
            fault_guard.reset()
            if (post_err := agent.post_submission_quota_error) is not None:
                agent.post_submission_quota_error = None
                await self._handle_quota_failover(worker_index, agent, post_err)
                return bool(submitted), None
            return bool(submitted), agent
        except AgentKickedTurnError:
            fault_guard.reset()
            slot = self._slot(worker_index)
            if not agent.agent_runtime.closed and not agent.state.is_terminal:
                slot.agent = agent
                return False, agent
            if slot.agent is agent:
                slot.agent = None
            return False, None
        except AgentQuotaExhaustedError as quota_err:
            await self._handle_quota_failover(worker_index, agent, quota_err)
            return False, None
        except AgentTurnError as err:
            if (
                is_conversation_local_turn_fault(err, include_exhausted_transient=True)
                and fault_guard.record_local_fault(str(step)) < 3
            ):
                await isolate_local_worker_fault(agent, reason=f"{step}: {err}")
                return False, agent
            raise
        except RuntimeError as rt_err:
            if is_closed_runtime_turn_race(
                rt_err,
                agent,
                workflow_stopping=self.workflow.should_stop_execution(),
            ):
                slot = self._slot(worker_index)
                if slot.agent is agent:
                    slot.agent = None
                return False, None
            raise

    async def _ensure_worker_agent(
        self,
        worker_index: int,
        workspace_id: str,
        current: ExperimenterAgent | None,
    ) -> ExperimenterAgent:
        slot = self._slot(worker_index)
        async with slot.lock:
            group = self.workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
            await group.reactivate_members(self.workflow)
            active = slot.agent if slot.agent is not None else current
            if (
                active is not None
                and not active.agent_runtime.closed
                and not active.state.is_terminal
                and not await self._retire_worker_if_over_quota(worker_index, active)
            ):
                group.drain_saved_inbox_into(
                    active,
                    role_prefix="experimenter",
                    extra_reserved_names=self.workflow.saved_workgroup_member_names(
                        EXPERIMENTERS_WORKGROUP_NAME
                    ),
                )
                slot.agent = active
                return active
            if active is not None and slot.agent is active:
                slot.agent = None
            await asyncio.to_thread(self._ensure_private_eval_dir)
            pref = slot.preferred_settings
            created = await self.workflow.agent_scheduler.create_agent(
                agent_class=ExperimenterAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=workspace_id,
                is_entry_agent=False,
                saved_agent_name=self._seat_name(worker_index),
                preferred_settings=pref[0] if pref else None,
                preferred_profile=pref[1] if pref else None,
            )
            slot.agent = created
            slot.saved_agent_name = created.agent_name
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            return created

    async def _handoff_worker_seat(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        reason: str,
        briefing: Turn1Briefing,
        planned: bool = True,
    ) -> str:
        successor = await retire_agent_onto_successor_seat(
            agent, reason=reason, briefing=briefing, planned=planned
        )
        slot = self._slot(worker_index)
        slot.agent = None
        slot.saved_agent_name = successor
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        return successor

    async def _retire_worker_if_over_quota(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        preserve_seat: bool = True,
    ) -> bool:
        if not agent.can_retire_if_over_quota():
            return False
        if preserve_seat:
            briefing = await asyncio.to_thread(
                build_default_boundary_briefing, agent, kind="boundary"
            )
            await self._handoff_worker_seat(
                worker_index,
                agent,
                reason=f"Live model switch from {agent.get_full_name()}",
                briefing=briefing,
                planned=False,
            )
            self._slot(worker_index).preferred_settings = None
            return True
        if not await agent.retire_if_over_quota():
            return False
        prior = agent.agent_name
        slot = self._slot(worker_index)
        slot.agent = None
        slot.preferred_settings = None
        if slot.saved_agent_name == prior:
            slot.saved_agent_name = ""
        logical = _logical_seat_name(prior)
        self._checkin_timers.pop(logical, None)
        self.workflow.checkpoint.experimenter_checkins.pop(logical, None)
        return True

    async def _rotate_worker_if_needed(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
    ) -> ExperimenterAgent | None:
        if (reason := check_boundary_rotation_due(agent)) is None:
            return agent
        worker_slot = self._slot(worker_index)
        async with worker_slot.lock:
            if agent.state.is_terminal:
                return None
            cfg = agent.agent_runtime.agent_config
            sched_slot = self.workflow.agent_scheduler.active_agents.get(agent)
            settings: ModelSettings = (
                sched_slot[1]
                if sched_slot
                else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            )
            worker_slot.preferred_settings = (
                settings,
                (agent.specialty, cfg.skills, cfg.knowledge),
            )
            wdir = self.worker_dir(agent.agent_name)
            facts = tuple(
                VerifiedFact(source=str(wdir), fact=line.lstrip("- ").strip())
                for line in agent.handoff_state_lines()
                if line.strip()
            )
            briefing = Turn1Briefing(
                kind="boundary",
                clarified_stage_goal=(
                    f"Continue evaluation work from `{wdir}` without disturbing running background jobs."
                ),
                verified_code_and_env_facts=facts,
            )
            await self._handoff_worker_seat(worker_index, agent, reason=reason, briefing=briefing)
            return None

    async def _handle_quota_failover(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
        error: AgentQuotaExhaustedError,
    ) -> None:
        target = (error.agent if isinstance(error.agent, ExperimenterAgent) else None) or agent
        prior_short = target.agent_name if target else ""
        prior_full = target.get_full_name() if target else ""
        successor_short, briefing, had_history = "", None, False

        async def _prepare() -> None:
            nonlocal successor_short, briefing, had_history
            self._slot(worker_index).preferred_settings = None
            if target is None:
                return
            for slot in self._slots.values():
                if slot.agent is target:
                    slot.agent = None
                    slot.preferred_settings = None
            had_history, successor_short = await prepare_quota_failover_successor(
                self.workflow, target
            )
            if had_history:
                briefing = await asyncio.to_thread(
                    build_default_boundary_briefing, target, kind="boundary"
                )
            if successor_short:
                self._set_worker_saved_agent_name(worker_index, successor_short)

        live_discard = (
            target
            if (target is not None and target.agent_name in target.workgroup.agents)
            else None
        )
        if not await self.workflow.resolve_quota_exhaustion(
            live_discard, error, required_roles=(ExperimenterAgent,), before_replace=_prepare
        ):
            raise error
        if target is not None and had_history:
            await finalize_quota_failover_handoff(
                self.workflow,
                target,
                prior_short=prior_short,
                prior_full=prior_full,
                successor_short=successor_short,
                error=error,
                briefing=briefing,
            )
        self.notify_queue()
