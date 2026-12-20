# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM reactive session monitor and ground-truth disk context builder across workflows.

`SessionMonitor` watches target session directories on disk with zero LLM token spend, waking
supervising or sidecar workflows (`rsi-default`, `sidecar-watchdog`) immediately on lifecycle
state transitions (`overlay_rejected`, `overlay_rolled_back`, `inner_experiment_team_blocked`, or
session exit) and on debounced progress (`#0` settlement, settled or failed nodes advancing,
Watchdog publication, or `timeout_seconds` elapsing).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

from forersi.agent_runtimes.saved_transcript import (
    discover_saved_members,
    list_saved_member_transcript_files,
)
from forersi.agent_runtimes.usage import collect_session_usage
from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories, write_private_text
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
    database_commit_token,
)
from forersi.workflow_runtimes.inflight_pulse import (
    InFlightPulseMonitor,
    InFlightWakeCriteria,
    MemberInFlightPulse,
)
from forersi.workflow_runtimes.metric_comparisons import (
    FRONTIER_BRIEF_FILENAME,
    MATURE_ARCHIVE_FILENAME,
)
from forersi.workflow_runtimes.session_location import is_foreign_os_path
from forersi.workflow_runtimes.task import TASK_DIR_NAME, Task
from forersi.workflow_runtimes.turn1_briefing import (
    read_kick_respawn_counts,
    read_planned_rotation_counts,
)
from forersi.workflow_runtimes.types import BASELINE_ID
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "InFlightPulseMonitor",
    "InFlightWakeCriteria",
    "MemberInFlightPulse",
    "SessionMonitor",
    "SessionSnapshot",
    "build_monitored_session_context",
    "capture_session_snapshot",
    "collect_target_accessible_directories",
    "evaluate_wakeup_reasons",
    "filter_non_report_primary_paths",
    "is_derived_summary_report_path",
    "resolve_monitored_session_target",
    "summarize_session_agent_conversations",
    "write_and_summarize_monitored_context",
]

MONITOR_POLL_SECONDS = 0.5
MAX_CACHED_POOL_SNAPSHOTS = 128
POOL_SNAPSHOT_CACHE_LOCK = threading.Lock()
POOL_SNAPSHOT_CACHE: OrderedDict[Path, tuple[tuple[object, ...], PoolCounters]] = OrderedDict()
SHARED_INFLIGHT_PULSE_MONITOR = InFlightPulseMonitor()
DERIVED_SUMMARY_REPORT_FILENAMES: frozenset[str] = frozenset(
    {
        "experiment_report.md",
        FRONTIER_BRIEF_FILENAME,
        MATURE_ARCHIVE_FILENAME,
        "record.md",
        "report.md",
    }
)


@dataclass(frozen=True, slots=True)
class PoolCounters:
    """Cached WAL-token-keyed `ExplorationPool` counters reused across unchanged `SessionMonitor` polls."""

    experiment_blocker: str | None = None
    baseline_settled: bool = False
    total_items: int = 0
    queued_items: int = 0
    experimenting_items: int = 0
    settled_items: int = 0
    reused_settled_items: int = 0
    mature_items: int = 0
    stage_evaluations_count: int = 0
    completed_stages_count: int = 0
    failed_attempts: int = 0


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """O(1) deterministic disk status snapshot of one monitored ForeRSI session."""

    session_name: str
    session_directory: str
    exists: bool = False
    state: str = "missing"
    workflow_spec: str | None = None
    stop_reason: str | None = None
    active_workflow_status: str | None = None
    active_workflow_dir: str | None = None
    active_workflow_fallback_dir: str | None = None
    active_workflow_previous_dir: str | None = None
    active_workflow_switched_at_seconds: float | None = None
    active_workflow_error: str | None = None
    experiment_blocker: str | None = None
    live_running_agents: int = 0
    baseline_settled: bool = False
    total_items: int = 0
    queued_items: int = 0
    experimenting_items: int = 0
    settled_items: int = 0
    reused_settled_items: int = 0
    mature_items: int = 0
    stage_evaluations_count: int = 0
    completed_stages_count: int = 0
    failed_attempts: int = 0
    watchdog_reports_count: int = 0
    watchdog_interventions_count: int = 0
    kick_respawns_count: int = 0

    def to_dict(self) -> dict[str, object]:
        """Convert this snapshot into a JSON-serializable dictionary."""
        return asdict(self)


class SessionMonitor:
    """Zero-token reactive watcher over one or more monitored session directories.

    Wakeup flow:
        capture baseline `SessionSnapshot` per monitored target
            --> loop every `MONITOR_POLL_SECONDS` until deadline or `interrupt_event`:
                +-- `interrupt_event` set                  --> wake (`operator_or_stop_signal`)
                +-- `active_workflow` rolled_back/rejected --> wake (`overlay_*`)
                +-- target `running` -> terminal/stopped   --> wake (`inner_session_*`)
                +-- `#0` baseline settled                  --> wake (`baseline_settled`)
                +-- verified Watchdog intervention         --> wake (`inner_watchdog_intervention_published`)
                +-- settled + failed >= `wake_after_events`--> wake (`inner_progress_advanced`)
                +-- monotonic() >= deadline                --> wake (`scheduled_check_window`)
    """

    def __init__(
        self,
        output_dir: Path,
        *,
        pulse_criteria: InFlightWakeCriteria | None = None,
    ) -> None:
        """Bind default `output_dir` and zero-LLM `InFlightPulseMonitor`."""
        self.output_dir = output_dir.resolve()
        self.seen_baseline_settled_sessions: set[str] = set()
        self.pulse_monitor = InFlightPulseMonitor(pulse_criteria)

    def sample_inflight_pulses(self, session_ref: str | None) -> tuple[MemberInFlightPulse, ...]:
        """Sample incremental mid-turn JSONL and workspace diff pulses for `session_ref`."""
        if not session_ref or not session_ref.strip():
            return ()
        _, _, session_dir = resolve_monitored_session_target(self.output_dir, session_ref.strip())
        return self.pulse_monitor.sample_session(session_dir)

    async def sample_inflight_pulses_async(
        self,
        session_ref: str | None,
    ) -> tuple[MemberInFlightPulse, ...]:
        """Sample incremental `MemberInFlightPulse` snapshots off the event loop."""
        if not session_ref or not session_ref.strip():
            return ()
        return await asyncio.to_thread(self.sample_inflight_pulses, session_ref)

    def snapshot(self, session_ref: str | None) -> SessionSnapshot | None:
        """Capture the current `SessionSnapshot` for `session_ref`, or `None` when unset."""
        if not session_ref or not session_ref.strip():
            return None
        name, out_root, _ = resolve_monitored_session_target(self.output_dir, session_ref.strip())
        return capture_session_snapshot(out_root, name)

    async def snapshot_async(self, session_ref: str | None) -> SessionSnapshot | None:
        """Capture `SessionSnapshot` off the event loop via `asyncio.to_thread`."""
        if not session_ref or not session_ref.strip():
            return None
        return await asyncio.to_thread(self.snapshot, session_ref)

    async def wait_for_wakeup(
        self,
        session_ref: str | None,
        *,
        extra_session_refs: Sequence[str] = (),
        timeout_seconds: float,
        wake_after_events: int = 1,
        min_routine_interval_seconds: float = 0.0,
        wake_on_watchdog_reports: bool = True,
        wake_on_inflight_pulses: bool = True,
        interrupt_event: asyncio.Event | None = None,
        on_poll: Callable[[], None] | None = None,
    ) -> tuple[SessionSnapshot | None, list[str]]:
        """Block with zero LLM spend until an urgent fault, mid-turn pulse signal, or `timeout_seconds`."""
        bounded_timeout = max(0.2, float(timeout_seconds))
        event_target = max(1, int(wake_after_events))
        targets: list[str] = []
        for candidate in (session_ref, *extra_session_refs):
            if candidate and candidate.strip() and candidate.strip() not in targets:
                targets.append(candidate.strip())

        baselines: dict[str, SessionSnapshot] = {}
        for ref in targets:
            snap = await self.snapshot_async(ref)
            if snap is not None:
                baselines[ref] = snap
                if snap.baseline_settled:
                    self.seen_baseline_settled_sessions.add(snap.session_directory)
                if wake_on_inflight_pulses and snap.exists and snap.live_running_agents > 0:
                    initial_pulses = await self.sample_inflight_pulses_async(ref)
                    self.pulse_monitor.seed_baseline(snap.session_directory, initial_pulses)

        started_at = monotonic()
        routine_ready_at = started_at + max(
            0.0,
            min(float(min_routine_interval_seconds), bounded_timeout),
        )
        deadline = started_at + bounded_timeout
        while True:
            if on_poll is not None:
                on_poll()
            if interrupt_event is not None and interrupt_event.is_set():
                return await self.snapshot_async(session_ref), ["operator_or_stop_signal"]

            now = monotonic()
            allow_routine = now >= routine_ready_at
            for ref in targets:
                baseline = baselines.get(ref)
                current = await self.snapshot_async(ref)
                if baseline is None or current is None:
                    continue
                reasons = evaluate_wakeup_reasons(
                    baseline,
                    current,
                    event_target=event_target,
                    baseline_already_seen=(
                        current.session_directory in self.seen_baseline_settled_sessions
                    ),
                    allow_routine=allow_routine or now >= deadline,
                    wake_on_watchdog_reports=wake_on_watchdog_reports,
                )
                if (
                    wake_on_inflight_pulses
                    and (allow_routine or now >= deadline)
                    and current.exists
                    and current.live_running_agents > 0
                ):
                    pulses = await self.sample_inflight_pulses_async(ref)
                    reasons.extend(
                        self.pulse_monitor.evaluate_wakeup_signals(
                            current.session_directory,
                            pulses,
                        )
                    )
                if reasons:
                    if "baseline_settled" in reasons:
                        self.seen_baseline_settled_sessions.add(current.session_directory)
                    prefix = (
                        f"[{current.session_name}] "
                        if len(targets) > 1 and ref != session_ref
                        else ""
                    )
                    tagged = [f"{prefix}{r}" if prefix else r for r in reasons]
                    return current, tagged

            if now >= deadline:
                return await self.snapshot_async(session_ref), ["scheduled_check_window"]

            sleep_slice = min(MONITOR_POLL_SECONDS, max(0.05, deadline - now))
            if interrupt_event is not None:
                try:
                    await asyncio.wait_for(interrupt_event.wait(), timeout=sleep_slice)
                    return await self.snapshot_async(session_ref), ["operator_or_stop_signal"]
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(sleep_slice)


def evaluate_wakeup_reasons(
    baseline: SessionSnapshot,
    current: SessionSnapshot,
    *,
    event_target: int,
    baseline_already_seen: bool = False,
    allow_routine: bool = True,
    wake_on_watchdog_reports: bool = True,
) -> list[str]:
    """Compare `current` against `baseline`, separating immediate lifecycle faults from progress deltas."""
    reasons: list[str] = []
    if (
        current.active_workflow_status in ("rolled_back", "rejected")
        and current.active_workflow_status != baseline.active_workflow_status
    ):
        reasons.append(f"overlay_{current.active_workflow_status}")

    if baseline.state == "running" and current.state != "running":
        reasons.append(f"inner_session_{current.state}")

    if current.experiment_blocker and current.experiment_blocker != baseline.experiment_blocker:
        reasons.append("inner_experiment_team_blocked")

    if not allow_routine:
        return reasons

    if not baseline_already_seen and not baseline.baseline_settled and current.baseline_settled:
        reasons.append("baseline_settled")

    if (
        wake_on_watchdog_reports
        and current.watchdog_interventions_count > baseline.watchdog_interventions_count
    ):
        reasons.append("inner_watchdog_intervention_published")

    if current.kick_respawns_count > baseline.kick_respawns_count:
        kick_delta = current.kick_respawns_count - baseline.kick_respawns_count
        reasons.append(f"inner_kick_respawn_published(kicks=+{kick_delta})")

    settled_delta = max(0, current.settled_items - baseline.settled_items)
    failed_delta = max(0, current.failed_attempts - baseline.failed_attempts)
    stage_delta = max(0, current.stage_evaluations_count - baseline.stage_evaluations_count)
    if settled_delta + failed_delta + stage_delta >= event_target:
        parts = [f"settled=+{settled_delta}", f"failed=+{failed_delta}"]
        if stage_delta > 0:
            parts.append(f"stages=+{stage_delta}")
        reasons.append(f"inner_progress_advanced({','.join(parts)})")
    return reasons


def resolve_monitored_session_target(
    default_output_dir: Path,
    session_ref: str,
) -> tuple[str, Path, Path]:
    """Resolve `session_ref` (bare name or explicit/relocated path) to `(name, out_dir, session_dir)`."""
    cleaned = session_ref.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid monitored session reference: {session_ref!r}")
    normalized = cleaned.replace("\\", "/").rstrip("/")
    foreign_os_path = is_foreign_os_path(cleaned)
    raw_path = Path(cleaned).expanduser() if not foreign_os_path else Path(normalized)
    looks_like_path = (
        foreign_os_path or "/" in normalized or raw_path.is_absolute() or len(raw_path.parts) > 1
    )
    if looks_like_path and not foreign_os_path:
        resolved_session = raw_path.resolve()
        name = resolved_session.name
        if not name or name in {".", ".."}:
            raise ValueError(f"Invalid monitored session path: {session_ref!r}")
        if resolved_session.is_dir():
            return name, resolved_session.parent.resolve(), resolved_session

    leaf_name = normalized.rsplit("/", 1)[-1].strip()
    if not leaf_name or leaf_name in {".", ".."} or (len(leaf_name) == 2 and leaf_name[1] == ":"):
        raise ValueError(f"Invalid monitored session path: {session_ref!r}")
    out_root = default_output_dir.resolve()
    local_candidate = WorkflowRunner.session_directory(out_root, leaf_name).resolve()
    if local_candidate.is_dir():
        return leaf_name, out_root, local_candidate
    # Break import cycle with sessions.manager -> workflow_runner -> session_monitor.
    from forersi.sessions.manager import resolve_session_storage

    with suppress(OSError, sqlite3.Error):
        bound_root = resolve_session_storage(leaf_name, out_root).resolve()
        if bound_root != out_root:
            bound_candidate = WorkflowRunner.session_directory(bound_root, leaf_name).resolve()
            if bound_candidate.is_dir():
                return leaf_name, bound_root, bound_candidate
    if looks_like_path and not foreign_os_path:
        resolved_session = raw_path.resolve()
        return resolved_session.name, resolved_session.parent.resolve(), resolved_session
    return leaf_name, out_root, local_candidate


def capture_session_snapshot(output_dir: Path, session_ref: str) -> SessionSnapshot:
    """Read deterministic disk-level status, overlay state, and `ExplorationPool` counters in O(1)."""
    session_name, _, session_dir = resolve_monitored_session_target(output_dir, session_ref)
    if not session_dir.is_dir():
        return SessionSnapshot(
            session_name=session_name,
            session_directory=str(session_dir),
            exists=False,
        )

    session_info, live_agents = read_runtime_files(session_dir)
    state = str(session_info.get("state") or "unknown")
    wf_spec = str(session_info["workflow_spec"]) if session_info.get("workflow_spec") else None
    stop_reason = str(session_info["stop_reason"]) if session_info.get("stop_reason") else None

    active_wf = session_info.get("active_workflow")
    active_workflow_status = (
        str(active_wf.get("status"))
        if isinstance(active_wf, dict) and active_wf.get("status")
        else None
    )
    active_workflow_dir = (
        str(active_wf.get("workflow_dir"))
        if isinstance(active_wf, dict) and active_wf.get("workflow_dir")
        else None
    )
    active_workflow_fallback_dir = (
        str(active_wf.get("fallback_dir"))
        if isinstance(active_wf, dict) and active_wf.get("fallback_dir")
        else None
    )
    active_workflow_previous_dir = (
        str(active_wf.get("previous_workflow_dir"))
        if isinstance(active_wf, dict) and active_wf.get("previous_workflow_dir")
        else None
    )
    raw_switched_at = (
        active_wf.get("switched_at_elapsed_seconds") if isinstance(active_wf, dict) else None
    )
    active_workflow_switched_at_seconds = (
        float(raw_switched_at)
        if isinstance(raw_switched_at, int | float)
        and not isinstance(raw_switched_at, bool)
        and raw_switched_at >= 0
        else None
    )
    active_workflow_error = (
        str(active_wf.get("error"))
        if isinstance(active_wf, dict) and active_wf.get("error")
        else None
    )
    if active_wf is None:
        history_file = (
            session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive" / "history.jsonl"
        )
        if history_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                non_empty_lines = [
                    ln.strip()
                    for ln in history_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                if non_empty_lines:
                    last_hist = json.loads(non_empty_lines[-1])
                    if isinstance(last_hist, dict) and last_hist.get("action") == "resume_reload":
                        hist_prev = last_hist.get("previous_workflow_spec")
                        if isinstance(hist_prev, str) and hist_prev.strip():
                            active_workflow_previous_dir = hist_prev.strip()
                        hist_switched = last_hist.get("switched_at_elapsed_seconds")
                        if (
                            isinstance(hist_switched, int | float)
                            and not isinstance(hist_switched, bool)
                            and hist_switched >= 0
                        ):
                            active_workflow_switched_at_seconds = float(hist_switched)
    running_agents = sum(1 for row in live_agents if row.get("state") in ("running", "queued"))

    counters = read_cached_pool_counters(session_dir)
    watchdog_store = WatchdogReports(session_dir)
    watchdog_reports_count = len(watchdog_store.published_names())
    watchdog_interventions_count = len(watchdog_store.intervention_names())
    kick_counts = read_kick_respawn_counts(
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
    )
    kick_respawns_count = sum(kick_counts.values())
    return SessionSnapshot(
        session_name=session_name,
        session_directory=str(session_dir),
        exists=True,
        state=state,
        workflow_spec=wf_spec,
        stop_reason=stop_reason,
        active_workflow_status=active_workflow_status,
        active_workflow_dir=active_workflow_dir,
        active_workflow_fallback_dir=active_workflow_fallback_dir,
        active_workflow_previous_dir=active_workflow_previous_dir,
        active_workflow_switched_at_seconds=active_workflow_switched_at_seconds,
        active_workflow_error=active_workflow_error,
        experiment_blocker=counters.experiment_blocker,
        live_running_agents=running_agents,
        baseline_settled=counters.baseline_settled,
        total_items=counters.total_items,
        queued_items=counters.queued_items,
        experimenting_items=counters.experimenting_items,
        settled_items=counters.settled_items,
        reused_settled_items=counters.reused_settled_items,
        mature_items=counters.mature_items,
        stage_evaluations_count=counters.stage_evaluations_count,
        completed_stages_count=counters.completed_stages_count,
        failed_attempts=counters.failed_attempts,
        watchdog_reports_count=watchdog_reports_count,
        watchdog_interventions_count=watchdog_interventions_count,
        kick_respawns_count=kick_respawns_count,
    )


def read_cached_pool_counters(session_dir: Path) -> PoolCounters:
    """Read `ExplorationPool` snapshot counters gated on SQLite DB+WAL `(ino, mtime_ns, size)`."""
    db_path = session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    token = database_commit_token(db_path)
    if token is None:
        with POOL_SNAPSHOT_CACHE_LOCK:
            POOL_SNAPSHOT_CACHE.pop(db_path, None)
        return PoolCounters()

    with POOL_SNAPSHOT_CACHE_LOCK:
        cached = POOL_SNAPSHOT_CACHE.get(db_path)
        if cached is not None and cached[0] == token:
            POOL_SNAPSHOT_CACHE.move_to_end(db_path)
            return cached[1]

    total_items = 0
    queued_items = 0
    experimenting_items = 0
    settled_items = 0
    reused_settled_items = 0
    mature_items = 0
    stage_evaluations_count = 0
    completed_stages_count = 0
    failed_attempts = 0
    baseline_settled = False
    experiment_blocker: str | None = None
    try:
        pool = ExplorationPool(session_dir, read_only=True)
        items, session_progress = pool.read_progress()
        post_token = database_commit_token(db_path)
        experiment_blocker = session_progress.experiment_blocker
        total_items = len(items)
        for item in items:
            exploration_id = item.exploration_id or ""
            if exploration_id == BASELINE_ID and item.status in ("mature", "retired"):
                baseline_settled = True
            if item.status == "queued_for_experiment":
                queued_items += 1
            elif item.status == "experimenting":
                experimenting_items += 1
            elif item.status == "mature":
                mature_items += 1
                if exploration_id != BASELINE_ID:
                    settled_items += 1
                    if item.reused_from is not None:
                        reused_settled_items += 1
            elif item.status in ("retired", "rejected"):
                settled_items += 1
                if item.reused_from is not None:
                    reused_settled_items += 1
            stage_evaluations_count += len(item.prior_stage_evaluations)
            completed_stages_count += len(item.prior_stage_durations)
            if exploration_id:
                failed_attempts += pool.archived_attempt_count(exploration_id, name=item.name)
    except Exception:
        return PoolCounters()

    counters = PoolCounters(
        experiment_blocker=experiment_blocker,
        baseline_settled=baseline_settled,
        total_items=total_items,
        queued_items=queued_items,
        experimenting_items=experimenting_items,
        settled_items=settled_items,
        reused_settled_items=reused_settled_items,
        mature_items=mature_items,
        stage_evaluations_count=stage_evaluations_count,
        completed_stages_count=completed_stages_count,
        failed_attempts=failed_attempts,
    )
    if post_token is not None and post_token == token:
        with POOL_SNAPSHOT_CACHE_LOCK:
            POOL_SNAPSHOT_CACHE[db_path] = (post_token, counters)
            POOL_SNAPSHOT_CACHE.move_to_end(db_path)
            while len(POOL_SNAPSHOT_CACHE) > MAX_CACHED_POOL_SNAPSHOTS:
                POOL_SNAPSHOT_CACHE.popitem(last=False)
    return counters


def is_derived_summary_report_path(candidate_path: str | Path) -> bool:
    """Return `True` when `candidate_path` is a derived/self-reported summary rather than a raw primary artifact.

    Derived reports (`report.md`, `frontier_brief.md`, `record.md`, `experiment_report.md`, and
    `watchdog/` Markdown/JSON digests) are outputs under audit and must never be trusted as
    sole evidence in place of raw harness transcripts, `lineage.sqlite3`, `artifacts/`, `shared/`
    scripts, or workspace source files.
    """
    resolved = Path(candidate_path)
    if resolved.name in DERIVED_SUMMARY_REPORT_FILENAMES:
        return True
    return resolved.parent.name == "watchdog" and resolved.suffix.lower() in {".json", ".md"}


def filter_non_report_primary_paths(paths: Sequence[str | Path]) -> list[str]:
    """Return entries from `paths` that point to raw primary sources rather than derived summary reports."""
    return [str(entry) for entry in paths if not is_derived_summary_report_path(entry)]


def summarize_session_agent_conversations(session_dir: Path) -> list[dict[str, object]]:
    """List per-member conversation JSONL paths on disk across the session and attached `subworkflows/`."""
    rows: list[dict[str, object]] = []
    scan_targets: list[tuple[str, Path]] = [("", session_dir)]
    subworkflows_root = session_dir / "subworkflows"
    if subworkflows_root.is_dir():
        for child_dir in sorted(subworkflows_root.iterdir()):
            if child_dir.is_dir():
                scan_targets.append((f"subworkflows/{child_dir.name}/", child_dir))

    for member_prefix, root_directory in scan_targets:
        wf_runtime_dir = (
            root_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        )
        planned_counts = read_planned_rotation_counts(wf_runtime_dir)
        kick_counts = read_kick_respawn_counts(wf_runtime_dir)
        for workgroup_name, agent_name in sorted(discover_saved_members(root_directory)):
            transcripts = list_saved_member_transcript_files(
                root_directory,
                workgroup_name,
                agent_name,
            )
            if not transcripts:
                continue
            ordered_paths = [str(transcript_path) for transcript_path in transcripts]
            local_member = f"{workgroup_name}/{agent_name}"
            total_resets = max(0, len(ordered_paths) - 1)
            planned_rotations = min(total_resets, planned_counts.get(local_member, 0))
            kick_respawns = min(
                max(0, total_resets - planned_rotations),
                kick_counts.get(local_member, 0),
            )
            rows.append(
                {
                    "member": f"{member_prefix}{local_member}",
                    "workgroup": workgroup_name,
                    "conversation_count": len(ordered_paths),
                    "reset_count": total_resets,
                    "planned_rotation_count": planned_rotations,
                    "kick_respawn_count": kick_respawns,
                    "unexpected_reset_count": max(
                        0, total_resets - planned_rotations - kick_respawns
                    ),
                    "latest_transcript_path": ordered_paths[-1],
                    "all_transcript_paths": ordered_paths,
                }
            )
    return rows


def build_monitored_session_context(
    default_output_dir: Path,
    session_ref: str | None,
    *,
    live_task: Task | None = None,
) -> dict[str, object] | None:
    """Return objective ground-truth file paths, node velocity, usage, and transcript paths for `session_ref`."""
    if not session_ref or not session_ref.strip():
        return None
    with suppress(Exception):
        _, _, session_dir = resolve_monitored_session_target(
            default_output_dir,
            session_ref.strip(),
        )
        if not session_dir.is_dir():
            return None
        _, live_agents = read_runtime_files(session_dir)
        db_path = session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        items = []
        metric_progress = []
        if db_path.is_file():
            target_pool = ExplorationPool(session_dir, read_only=True)
            items = target_pool.list()
            metric_progress = target_pool.comparison_catalog()
        usage = collect_session_usage(session_dir, items=items)
        active_secs = max(
            usage.active_seconds or 0.0,
            live_task.elapsed_seconds if live_task is not None else 0.0,
        )
        configured_units = 0
        budget_status: dict[str, object] | None = None
        if (session_dir / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME).is_dir():
            with suppress(Exception):
                saved_task = Task(session_dir, auto_start_clock=False)
                saved_task.base_elapsed_seconds = max(saved_task.base_elapsed_seconds, active_secs)
                if live_task is not None:
                    saved_task.sync_usage(
                        total_tokens=live_task.used_tokens,
                        cost_usd=live_task.used_cost_usd,
                        by_harness=live_task.by_harness_usage,
                        priced_tokens=live_task.used_priced_tokens,
                        unpriced_tokens=live_task.used_unpriced_tokens,
                    )
                saved_task.sync_usage(
                    total_tokens=usage.total.total_tokens,
                    cost_usd=usage.total.cost_usd,
                    by_harness=usage.by_harness,
                    priced_tokens=usage.total.priced_tokens,
                    unpriced_tokens=usage.total.unpriced_tokens,
                )
                budget_status = saved_task.budget_status()
                if (current_revision := saved_task.current_task) is not None:
                    configured_units = len(
                        current_revision.task_submission.constraints.resources.experiment_resources.units
                    )
        unit_utilization = (
            round(min(1.0, usage.experiment_unit_seconds / (active_secs * configured_units)), 3)
            if active_secs >= 1.0 and configured_units >= 1
            else None
        )
        nodes_summary: list[dict[str, object]] = []
        explorations_dir = (session_dir / EXPLORATIONS_DIR_NAME).resolve()
        workspaces_dir = (session_dir / "workspaces").resolve()
        target_pool_for_paths = (
            ExplorationPool(session_dir, read_only=True) if db_path.is_file() else None
        )
        for item in items:
            exploration_id = item.exploration_id or ""
            node_usage = usage.by_node.get(exploration_id)
            artifacts_dir: str | None = None
            patch_path: str | None = None
            if target_pool_for_paths is not None and exploration_id:
                item_dir = target_pool_for_paths.item_directory(exploration_id, item.name)
                candidate_artifacts = (item_dir / "artifacts").resolve()
                if candidate_artifacts.is_dir():
                    artifacts_dir = str(candidate_artifacts)
                candidate_patch = (item_dir / "workspace.patch").resolve()
                if candidate_patch.is_file():
                    patch_path = str(candidate_patch)
            workspace_path = (
                str(Path(item.code_workspace_path).resolve())
                if item.code_workspace_path and Path(item.code_workspace_path).exists()
                else patch_path
            )
            nodes_summary.append(
                {
                    "id": exploration_id,
                    "name": item.name,
                    "status": item.status,
                    "parents": list(item.parent_exploration_ids),
                    "reused_from": item.reused_from,
                    "stages": len(item.prior_stage_evaluations) + (1 if item.measurements else 0),
                    "adopted_conditions": list(item.adopted_conditions),
                    "started_at_seconds": item.started_at_seconds,
                    "measured_at_seconds": item.measured_at_seconds,
                    "node_duration_seconds": item.node_duration_seconds(
                        active_secs if active_secs > 0 else None
                    ),
                    "experiment_seconds": item.total_experiment_seconds(),
                    "turns": node_usage.turns if node_usage is not None else 0,
                    "cost_usd": round(node_usage.cost_usd, 4) if node_usage is not None else 0.0,
                    "author": item.explorer_name,
                    "model": item.explorer_model,
                    "workflow_source": item.workflow_source,
                    "workspace_or_patch_path": workspace_path,
                    "artifacts_directory": artifacts_dir,
                }
            )
        conversations = summarize_session_agent_conversations(session_dir)
        planned_rotations = {
            str(row["member"]): planned_count
            for row in conversations
            if isinstance(planned_count := row.get("planned_rotation_count"), int)
            and planned_count > 0
            and str(row.get("workgroup") or "") not in {"checkers", "global"}
            and not str(row.get("member", "")).startswith(("checkers/", "global/"))
        }
        stateful_resets = {
            str(row["member"]): unexpected_count
            for row in conversations
            if isinstance(unexpected_count := row.get("unexpected_reset_count"), int)
            and unexpected_count > 0
            and str(row.get("workgroup") or "") not in {"checkers", "global"}
            and not str(row.get("member", "")).startswith(("checkers/", "global/"))
        }
        kick_respawns = {
            str(row["member"]): kick_count
            for row in conversations
            if isinstance(kick_count := row.get("kick_respawn_count"), int)
            and kick_count > 0
            and str(row.get("workgroup") or "") not in {"checkers", "global"}
            and not str(row.get("member", "")).startswith(("checkers/", "global/"))
        }
        inflight_pulses = [
            pulse.to_dict()
            for pulse in SHARED_INFLIGHT_PULSE_MONITOR.sample_session(
                session_dir,
                live_agents=live_agents,
                items=items,
            )
        ]
        watchdog_paths = [str(p.resolve()) for p in WatchdogReports(session_dir).list()]
        coord_transcripts = [
            p
            for row in conversations
            if str(row.get("member", "")).startswith("global/coordinator")
            and isinstance(raw_paths := row.get("all_transcript_paths"), list)
            for p in raw_paths
            if isinstance(p, str)
        ]
        all_transcript_paths = [
            p
            for row in conversations
            if isinstance(raw_paths := row.get("all_transcript_paths"), list)
            for p in raw_paths
            if isinstance(p, str)
        ]
        intent_file = (session_dir / "shared" / "operator_intent.md").resolve()
        disk_free_gib: float | None = None
        with suppress(OSError):
            disk_free_gib = round(shutil.disk_usage(session_dir).free / (1024**3), 2)
        return {
            "session_directory": str(session_dir),
            "explorations_directory": str(explorations_dir),
            "workspaces_directory": str(workspaces_dir),
            "database_path": str(db_path.resolve()),
            "shared_directory": str((session_dir / "shared").resolve()),
            "operator_intent_path": str(intent_file) if intent_file.is_file() else None,
            "coordinator_transcript_paths": coord_transcripts,
            "all_transcript_paths": all_transcript_paths,
            "knowledge_base_directory": str((session_dir / "knowledge_base").resolve()),
            "workflow_log_path": str(WorkflowRunner.host_log_path(session_dir).resolve()),
            "report_path": str((session_dir / "report.md").resolve()),
            "report_assets_directory": str((session_dir / "report_assets").resolve()),
            "frontier_brief_path": str(
                (session_dir / EXPLORATIONS_DIR_NAME / FRONTIER_BRIEF_FILENAME).resolve()
            ),
            "watchdog_report_paths": watchdog_paths,
            "disk_free_gib": disk_free_gib,
            "metric_progress": metric_progress,
            "nodes_summary": nodes_summary,
            "budget_status": budget_status,
            "usage": {
                "active_seconds": round(active_secs, 1) if active_secs > 0 else 0.0,
                "experiment_seconds": usage.experiment_seconds,
                "experiment_unit_seconds": usage.experiment_unit_seconds,
                "configured_resource_units": configured_units,
                "time_weighted_unit_utilization": unit_utilization,
                "total_turns": usage.total.turns,
                "total_tokens": usage.total.total_tokens,
                "cache_hit_rate": (
                    round(usage.total.cache_hit_rate, 3)
                    if usage.total.cache_hit_rate is not None
                    else None
                ),
                "cost_usd": round(usage.total.cost_usd, 4),
                "by_role": {
                    role: {
                        "turns": stats.turns,
                        "total_tokens": stats.total_tokens,
                        "cost_usd": round(stats.cost_usd, 4),
                    }
                    for role, stats in usage.by_role.items()
                },
                "by_harness": {
                    harness_key: {
                        "turns": stats.turns,
                        "total_tokens": stats.total_tokens,
                        "cost_usd": round(stats.cost_usd, 4),
                    }
                    for harness_key, stats in usage.by_harness.items()
                },
            },
            "planned_context_rotations": planned_rotations,
            "kick_respawns": kick_respawns,
            "stateful_role_resets": stateful_resets,
            "inflight_pulses": inflight_pulses,
            "live_agents": live_agents,
            "agent_conversations": conversations,
        }
    return None


def collect_target_accessible_directories(
    target_dir: Path | None,
    *,
    pool: ExplorationPool | None = None,
) -> tuple[Path, ...]:
    """Return `<target_dir>` and any existing external `code_workspace_path` roots for `--add-dir`."""
    if target_dir is None:
        return ()
    resolved_target = target_dir.expanduser().resolve()
    directories: list[Path] = [resolved_target]
    effective_pool = pool
    if (
        effective_pool is None
        and (resolved_target / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        with suppress(OSError, ValueError):
            effective_pool = ExplorationPool(resolved_target, read_only=True)
    if effective_pool is not None:
        with suppress(OSError, ValueError):
            for item in effective_pool.list():
                if not item.code_workspace_path:
                    continue
                workspace_path = Path(item.code_workspace_path).expanduser().resolve()
                if (
                    workspace_path.is_dir()
                    and not workspace_path.is_relative_to(resolved_target)
                    and workspace_path not in directories
                ):
                    directories.append(workspace_path)
    return prune_covered_directories(directories)


def read_runtime_files(session_dir: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Read `runtime/workflow.json`, `active_workflow.json`, and `agent_states.json` without mutating disk."""
    runtime_dir = WorkflowRunner.runtime_directory(session_dir)
    session_info: dict[str, object] = {}
    record: dict[str, object] | None = None
    try:
        record = WorkflowRunner.read_workflow_session(session_dir)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        raw_rec_file = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
        if raw_rec_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed = json.loads(raw_rec_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    record = parsed
    if record is not None:
        session_info["state"] = record.get("state")
        session_info["workflow_spec"] = record.get("workflow_spec")
        if record.get("stop_reason"):
            session_info["stop_reason"] = record.get("stop_reason")

    active_wf_file = runtime_dir / "active_workflow.json"
    if active_wf_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed_wf = json.loads(active_wf_file.read_text(encoding="utf-8"))
            if isinstance(parsed_wf, dict):
                session_info["active_workflow"] = parsed_wf

    live_agents: list[dict[str, object]] = []
    states_file = runtime_dir / "agent_states.json"
    if states_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(states_file.read_text(encoding="utf-8"))
            members = payload.get("members") if isinstance(payload, dict) else None
            if isinstance(members, list):
                for row in members:
                    if not isinstance(row, dict):
                        continue
                    workgroup = str(row.get("workgroup") or "").strip()
                    agent = str(row.get("agent") or "").strip()
                    if workgroup and agent:
                        live_agents.append(
                            {
                                "member": f"{workgroup}/{agent}",
                                "role": row.get("role"),
                                "state": row.get("state"),
                                "step": row.get("step"),
                                "item_ids": row.get("item_ids") or [],
                                "model": row.get("model"),
                                "transcript_path": row.get("transcript_path"),
                            }
                        )
    return session_info, live_agents


def write_and_summarize_monitored_context(
    session_directory: Path,
    full_context: Mapping[str, object] | None,
    *,
    coverage_cursor: Mapping[str, object] | None = None,
    filename: str = "target_context_snapshot.json",
    max_json_bytes: int = 3000,
) -> tuple[Path | None, dict[str, object] | None]:
    """Persist full monitored `target_context` on disk and return an `O(1)` `<=3 KB` prompt summary."""
    if not full_context:
        return None, None
    snapshot_path = (
        session_directory.expanduser().resolve() / WorkflowConfig.RUNTIME_DIR_NAME / filename
    )
    snapshot_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        snapshot_path,
        json.dumps(dict(full_context), ensure_ascii=False, indent=2, default=str) + "\n",
    )

    raw_nodes = full_context.get("nodes_summary")
    nodes = (
        [row for row in raw_nodes if isinstance(row, Mapping)]
        if isinstance(raw_nodes, list)
        else []
    )
    active_nodes = [
        row for row in nodes if str(row.get("status") or "") in ACTIVE_EXPLORATION_STATUSES
    ]
    settled_nodes = [
        row for row in nodes if str(row.get("status") or "") not in ACTIVE_EXPLORATION_STATUSES
    ]
    mature_count = sum(1 for row in nodes if row.get("status") == "mature")
    retired_count = sum(1 for row in nodes if row.get("status") == "retired")

    raw_transcripts = full_context.get("all_transcript_paths")
    transcripts = (
        [str(p) for p in raw_transcripts if isinstance(p, str)]
        if isinstance(raw_transcripts, list)
        else []
    )
    raw_reports = full_context.get("watchdog_report_paths")
    watchdog_reports = (
        [str(p) for p in raw_reports if isinstance(p, str)] if isinstance(raw_reports, list) else []
    )
    raw_metrics = full_context.get("metric_progress")
    metric_rows = (
        [row for row in raw_metrics if isinstance(row, Mapping)]
        if isinstance(raw_metrics, list)
        else []
    )
    raw_usage = full_context.get("usage")
    usage_map = raw_usage if isinstance(raw_usage, Mapping) else {}
    raw_budget_status = full_context.get("budget_status")
    budget_status_map = (
        dict(raw_budget_status)
        if isinstance(raw_budget_status, Mapping) and raw_budget_status
        else None
    )
    raw_resets = full_context.get("stateful_role_resets")
    resets_map = raw_resets if isinstance(raw_resets, Mapping) else {}
    raw_kicks = full_context.get("kick_respawns")
    kicks_map = dict(raw_kicks) if isinstance(raw_kicks, Mapping) and raw_kicks else {}
    raw_pulses = full_context.get("inflight_pulses")
    pulse_rows = (
        [row for row in raw_pulses if isinstance(row, Mapping)]
        if isinstance(raw_pulses, list)
        else []
    )
    disk_free = full_context.get("disk_free_gib")

    anomalies: list[str] = []
    if resets_map:
        anomalies.append(f"stateful_role_resets={dict(resets_map)}")
    if isinstance(disk_free, (int, float)) and float(disk_free) < 8.0:
        anomalies.append(f"low_disk_free_gib={disk_free}")

    def compact_node_row(row: Mapping[str, object], *, name_limit: int) -> dict[str, object]:
        raw_parents = row.get("parents")
        entry: dict[str, object] = {
            "id": str(row.get("id") or ""),
            "name": str(row.get("name") or "")[:name_limit],
            "status": row.get("status"),
            "parents": list(raw_parents) if isinstance(raw_parents, (list, tuple)) else [],
        }
        for key in ("turns", "cost_usd", "experiment_seconds"):
            val = row.get(key)
            if val:
                entry[key] = val
        return entry

    def compact_leader_row(row: Mapping[str, object]) -> dict[str, object]:
        return {
            key: row.get(key)
            for key in ("condition", "metric", "best_id", "best_value", "settled_since_best")
            if row.get(key) is not None
        }

    def build_summary(
        *,
        node_limit: int,
        name_limit: int,
        leader_limit: int,
        report_limit: int,
        transcript_limit: int,
        include_extra_paths: bool,
    ) -> dict[str, object]:
        selected_active = active_nodes[: min(6, node_limit)]
        remaining_slots = max(0, node_limit - len(selected_active))
        selected_settled = settled_nodes[-remaining_slots:] if remaining_slots > 0 else []
        selected_nodes = [
            compact_node_row(row, name_limit=name_limit)
            for row in (*selected_active, *selected_settled)
        ]
        summary: dict[str, object] = {
            "snapshot_path": str(snapshot_path),
            "session_directory": full_context.get("session_directory"),
            "database_path": full_context.get("database_path"),
            "counts": {
                "total_nodes": len(nodes),
                "mature_nodes": mature_count,
                "retired_nodes": retired_count,
                "active_nodes": len(active_nodes),
                "transcript_files": len(transcripts),
                "watchdog_reports": len(watchdog_reports),
            },
            "active_or_recent_nodes": selected_nodes,
            "frontier_leaders": [compact_leader_row(row) for row in metric_rows[:leader_limit]],
            "usage": {
                key: usage_map.get(key)
                for key in (
                    "active_seconds",
                    "total_turns",
                    "total_tokens",
                    "cost_usd",
                    "time_weighted_unit_utilization",
                )
                if usage_map.get(key) is not None
            },
            "disk_free_gib": disk_free,
            "planned_context_rotations": full_context.get("planned_context_rotations") or {},
            "kick_respawns": kicks_map,
            "stateful_role_resets": full_context.get("stateful_role_resets") or {},
            "active_anomalies": anomalies,
            "recent_watchdog_reports": watchdog_reports[-report_limit:] if report_limit > 0 else [],
            "all_transcript_paths": transcripts[-transcript_limit:] if transcript_limit > 0 else [],
        }
        if pulse_rows and include_extra_paths:
            summary["inflight_pulses"] = [
                {
                    key: row.get(key)
                    for key in (
                        "member",
                        "step",
                        "item_ids",
                        "tool_calls_total",
                        "consecutive_tool_error_streak",
                        "writes_since_last_exec",
                        "workspace_added_lines",
                        "compaction_events",
                    )
                    if row.get(key) not in (None, 0, (), [])
                }
                for row in pulse_rows[:4]
            ]
        if budget_status_map is not None:
            summary["budget_status"] = budget_status_map
        if include_extra_paths:
            for key in (
                "shared_directory",
                "operator_intent_path",
                "knowledge_base_directory",
                "report_path",
                "frontier_brief_path",
            ):
                if full_context.get(key) is not None:
                    summary[key] = full_context.get(key)
        if coverage_cursor:
            summary["coverage_cursor"] = dict(coverage_cursor)
        return summary

    summary = build_summary(
        node_limit=12,
        name_limit=48,
        leader_limit=4,
        report_limit=5,
        transcript_limit=4,
        include_extra_paths=True,
    )
    budgets = (
        (10, 36, 4, 3, 2, True),
        (6, 28, 3, 2, 1, True),
        (4, 24, 2, 1, 1, False),
        (2, 20, 1, 0, 1, False),
        (0, 16, 0, 0, 1, False),
    )
    for node_lim, name_lim, leader_lim, report_lim, tx_lim, extra_paths in budgets:
        if (
            len(json.dumps(summary, ensure_ascii=False, default=str).encode("utf-8"))
            <= max_json_bytes
        ):
            break
        summary = build_summary(
            node_limit=node_lim,
            name_limit=name_lim,
            leader_limit=leader_lim,
            report_limit=report_lim,
            transcript_limit=tx_lim,
            include_extra_paths=extra_paths,
        )
    return snapshot_path, summary
