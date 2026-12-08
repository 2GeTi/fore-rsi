# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM inner-session anomaly monitor and disk forensic snapshotter for `DefaultRsiWorkflow`.

`InnerSessionMonitor` watches one or more supervised Layer-1 session directories on disk with zero
LLM token spend, waking `Supervisor` immediately on `#0` baseline settlement (Hour-1 Ruler Audit),
first-wave live transcripts (Mid-Flight Code/Research Audit), retired sub-metric near-winners,
inner Watchdog publications, live overlay rollbacks, or session exits. Direct inner-session launch,
steering, hot-switching, and reload operations are executed by `Supervisor` directly via native
shell commands (`forersi` CLI, `runtime/.workflow-switch`, and `runtime/.supervisor-steer`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.task import TASK_DIR_NAME, Task
from forersi.workflow_runtimes.trajectory_digest import (
    build_trajectory_digest,
    find_retired_submetric_wins,
    summarize_live_runtime_state,
    summarize_log_friction,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "InnerSessionMonitor",
    "InnerSessionSnapshot",
    "build_compact_inner_forensics",
    "capture_inner_snapshot",
    "evaluate_wakeup_reasons",
    "resolve_inner_session_target",
]

MONITOR_POLL_SECONDS = 0.5


@dataclass(frozen=True, slots=True)
class InnerSessionSnapshot:
    """O(1) disk-level forensic and anomaly telemetry snapshot of one supervised Layer-1 session."""

    session_name: str
    session_directory: str
    exists: bool = False
    state: str = "missing"
    workflow_spec: str | None = None
    stop_reason: str | None = None
    active_workflow_status: str | None = None
    active_workflow_dir: str | None = None
    active_workflow_error: str | None = None
    live_running_agents: int = 0
    active_experiment_leases: int = 0
    configured_resource_units: int = 0
    has_transcripts: bool = False
    baseline_settled: bool = False
    total_items: int = 0
    settled_items: int = 0
    mature_items: int = 0
    failed_attempts: int = 0
    friction_events: int = 0
    max_settled_since_best: int = 0
    retired_submetric_wins_count: int = 0
    watchdog_reports_count: int = 0

    def to_dict(self) -> dict[str, object]:
        """Convert this snapshot into a JSON-serializable dictionary."""
        return asdict(self)


class InnerSessionMonitor:
    """Zero-token reactive watcher over one or more supervised Layer-1 session directories.

    Wakeup flow:
        capture baseline `InnerSessionSnapshot` per monitored target
            --> loop every `MONITOR_POLL_SECONDS` until deadline or `interrupt_event`:
                +-- `interrupt_event` set                  --> wake (`operator_or_stop_signal`)
                +-- `active_workflow` rolled_back/rejected --> wake (`overlay_*`)
                +-- inner `running` -> terminal/stopped    --> wake (`inner_session_*`)
                +-- `#0` baseline settled                  --> wake (`baseline_settled_hour1_audit`)
                +-- first live transcripts / `#1` spawned  --> wake (`early_first_wave_activity`)
                +-- new retired sub-metric near-winner     --> wake (`retired_submetric_win_observed`)
                +-- new inner Watchdog review published    --> wake (`inner_watchdog_report_published`)
                +-- settled + failed + friction >= target  --> wake (`inner_events_advanced`)
                +-- monotonic() >= deadline                --> wake (`scheduled_check_window`)
    """

    def __init__(self, output_dir: Path) -> None:
        """Bind default `output_dir` holding sibling/child Layer-1 session directories."""
        self.output_dir = output_dir.resolve()
        self.seen_early_wave_sessions: set[str] = set()
        self.seen_baseline_settled_sessions: set[str] = set()

    def snapshot(self, session_ref: str | None) -> InnerSessionSnapshot | None:
        """Capture the current `InnerSessionSnapshot` for `session_ref`, or `None` when unset."""
        if not session_ref or not session_ref.strip():
            return None
        name, out_root, _ = resolve_inner_session_target(self.output_dir, session_ref.strip())
        return capture_inner_snapshot(out_root, name)

    async def wait_for_wakeup(
        self,
        session_ref: str | None,
        *,
        extra_session_refs: Sequence[str] = (),
        timeout_seconds: float,
        wake_after_events: int = 1,
        interrupt_event: asyncio.Event | None = None,
    ) -> tuple[InnerSessionSnapshot | None, list[str]]:
        """Block with zero LLM spend until a meaningful inner-session transition or `timeout_seconds`."""
        bounded_timeout = max(0.2, float(timeout_seconds))
        event_target = max(1, int(wake_after_events))
        targets: list[str] = []
        for candidate in (session_ref, *extra_session_refs):
            if candidate and candidate.strip() and candidate.strip() not in targets:
                targets.append(candidate.strip())

        baselines: dict[str, InnerSessionSnapshot] = {}
        for ref in targets:
            snap = self.snapshot(ref)
            if snap is not None:
                baselines[ref] = snap
                if snap.has_transcripts and snap.total_items > 1:
                    self.seen_early_wave_sessions.add(snap.session_directory)
                if snap.baseline_settled:
                    self.seen_baseline_settled_sessions.add(snap.session_directory)

        deadline = monotonic() + bounded_timeout
        while True:
            if interrupt_event is not None and interrupt_event.is_set():
                return self.snapshot(session_ref), ["operator_or_stop_signal"]

            now = monotonic()
            if now >= deadline:
                return self.snapshot(session_ref), ["scheduled_check_window"]

            sleep_slice = min(MONITOR_POLL_SECONDS, max(0.05, deadline - now))
            if interrupt_event is not None:
                try:
                    await asyncio.wait_for(interrupt_event.wait(), timeout=sleep_slice)
                    return self.snapshot(session_ref), ["operator_or_stop_signal"]
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(sleep_slice)

            for ref in targets:
                baseline = baselines.get(ref)
                current = self.snapshot(ref)
                if baseline is None or current is None:
                    continue
                reasons = evaluate_wakeup_reasons(
                    baseline,
                    current,
                    event_target=event_target,
                    early_wave_already_seen=(
                        current.session_directory in self.seen_early_wave_sessions
                    ),
                    baseline_already_seen=(
                        current.session_directory in self.seen_baseline_settled_sessions
                    ),
                )
                if reasons:
                    if "early_first_wave_activity" in reasons:
                        self.seen_early_wave_sessions.add(current.session_directory)
                    if "baseline_settled_hour1_audit" in reasons:
                        self.seen_baseline_settled_sessions.add(current.session_directory)
                    prefix = (
                        f"[{current.session_name}] "
                        if len(targets) > 1 and ref != session_ref
                        else ""
                    )
                    tagged = [f"{prefix}{r}" if prefix else r for r in reasons]
                    return current, tagged


def evaluate_wakeup_reasons(
    baseline: InnerSessionSnapshot,
    current: InnerSessionSnapshot,
    *,
    event_target: int,
    early_wave_already_seen: bool,
    baseline_already_seen: bool = False,
) -> list[str]:
    """Compare `current` against `baseline` and return non-empty wakeup reason tags when triggered."""
    reasons: list[str] = []
    if (
        current.active_workflow_status in ("rolled_back", "rejected")
        and current.active_workflow_status != baseline.active_workflow_status
    ):
        reasons.append(f"overlay_{current.active_workflow_status}")

    if baseline.state == "running" and current.state != "running":
        reasons.append(f"inner_session_{current.state}")

    if not baseline_already_seen and not baseline.baseline_settled and current.baseline_settled:
        reasons.append("baseline_settled_hour1_audit")

    if not early_wave_already_seen and (
        (not baseline.has_transcripts and current.has_transcripts)
        or (baseline.total_items <= 1 and current.total_items > baseline.total_items)
    ):
        reasons.append("early_first_wave_activity")

    if current.retired_submetric_wins_count > baseline.retired_submetric_wins_count:
        reasons.append(
            f"retired_submetric_win_observed(count={current.retired_submetric_wins_count})"
        )

    if current.watchdog_reports_count > baseline.watchdog_reports_count:
        reasons.append("inner_watchdog_report_published")

    settled_delta = max(0, current.settled_items - baseline.settled_items)
    failed_delta = max(0, current.failed_attempts - baseline.failed_attempts)
    friction_delta = max(0, current.friction_events - baseline.friction_events)
    if settled_delta + failed_delta + friction_delta >= event_target:
        reasons.append(
            f"inner_events_advanced(settled=+{settled_delta},failed=+{failed_delta},friction=+{friction_delta})"
        )
    return reasons


def resolve_inner_session_target(
    default_output_dir: Path,
    session_ref: str,
) -> tuple[str, Path, Path]:
    """Resolve `session_ref` (bare name or explicit session directory path) to `(name, out_dir, session_dir)`."""
    cleaned = session_ref.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid inner session reference: {session_ref!r}")
    raw_path = Path(cleaned).expanduser()
    if raw_path.is_absolute() or len(raw_path.parts) > 1:
        resolved_session = raw_path.resolve()
        name = resolved_session.name
        if not name or name in {".", ".."}:
            raise ValueError(f"Invalid inner session path: {session_ref!r}")
        return name, resolved_session.parent.resolve(), resolved_session
    out_root = default_output_dir.resolve()
    return cleaned, out_root, WorkflowRunner.session_directory(out_root, cleaned).resolve()


def capture_inner_snapshot(output_dir: Path, session_ref: str) -> InnerSessionSnapshot:
    """Read disk-level status, overlay state, transcripts, pool anomalies, and log friction in O(1)."""
    session_name, _, session_dir = resolve_inner_session_target(output_dir, session_ref)
    if not session_dir.is_dir():
        return InnerSessionSnapshot(
            session_name=session_name,
            session_directory=str(session_dir),
            exists=False,
        )

    session_info, live_agents = summarize_live_runtime_state(session_dir)
    state = str(session_info.get("state") or "unknown")
    wf_spec = str(session_info["workflow_spec"]) if session_info.get("workflow_spec") else None
    stop_reason = str(session_info["stop_reason"]) if session_info.get("stop_reason") else None

    active_wf = session_info.get("active_workflow")
    aw_status = (
        str(active_wf.get("status"))
        if isinstance(active_wf, dict) and active_wf.get("status")
        else None
    )
    aw_dir = (
        str(active_wf.get("workflow_dir"))
        if isinstance(active_wf, dict) and active_wf.get("workflow_dir")
        else None
    )
    aw_err = (
        str(active_wf.get("error"))
        if isinstance(active_wf, dict) and active_wf.get("error")
        else None
    )

    leases = session_info.get("active_experiment_leases")
    active_leases_count = len(leases) if isinstance(leases, dict) else 0

    configured_units = 0
    if (session_dir / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME).is_dir():
        with suppress(Exception):
            saved_task = Task(session_dir, auto_start_clock=False)
            if (rev := saved_task.current_task) is not None:
                configured_units = len(
                    rev.task_submission.constraints.resources.experiment_resources.units
                )

    running_agents = sum(1 for row in live_agents if row.get("state") in ("running", "queued"))
    has_live_transcript = any(
        isinstance(p := row.get("transcript_path"), str) and p and Path(p).is_file()
        for row in live_agents
    )
    harnesses_dir = WorkflowRunner.harnesses_directory(session_dir)
    has_saved_files = harnesses_dir.is_dir() and any(harnesses_dir.rglob("member-*"))

    total_items = 0
    settled_items = 0
    mature_items = 0
    failed_attempts = 0
    baseline_settled = False
    max_settled_since_best = 0
    retired_submetric_wins_count = 0
    db_path = session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if db_path.is_file():
        with suppress(Exception):
            pool = ExplorationPool(session_dir, read_only=True)
            items = pool.list()
            total_items = len(items)
            for item in items:
                eid = item.exploration_id or ""
                if eid == BASELINE_ID and item.status in ("mature", "retired"):
                    baseline_settled = True
                if item.status == "mature":
                    mature_items += 1
                    if eid != BASELINE_ID:
                        settled_items += 1
                elif item.status in ("retired", "rejected"):
                    settled_items += 1
                elif item.status == "experimenting":
                    active_leases_count = max(active_leases_count, 1)
                if eid:
                    failed_attempts += pool.archived_attempt_count(eid, name=item.name)
            catalog = pool.comparison_catalog()
            for row in catalog:
                val = row.get("settled_since_best")
                if isinstance(val, int) and val > max_settled_since_best:
                    max_settled_since_best = val
            retired_submetric_wins_count = len(find_retired_submetric_wins(items))

    wd_count = len(WatchdogReports(session_dir).list())
    friction = summarize_log_friction(WorkflowRunner.host_log_path(session_dir))
    rej_counts = friction.get("tool_rejection_counts")
    total_rej = sum(rej_counts.values()) if isinstance(rej_counts, dict) else 0
    retries = (
        len(friction.get("step_retry_events", ()))
        if isinstance(friction.get("step_retry_events"), list)
        else 0
    )
    hook_errs = (
        len(friction.get("evolved_hook_errors", ()))
        if isinstance(friction.get("evolved_hook_errors"), list)
        else 0
    )

    return InnerSessionSnapshot(
        session_name=session_name,
        session_directory=str(session_dir),
        exists=True,
        state=state,
        workflow_spec=wf_spec,
        stop_reason=stop_reason,
        active_workflow_status=aw_status,
        active_workflow_dir=aw_dir,
        active_workflow_error=aw_err,
        live_running_agents=running_agents,
        active_experiment_leases=active_leases_count,
        configured_resource_units=configured_units,
        has_transcripts=bool(has_live_transcript or has_saved_files),
        baseline_settled=baseline_settled,
        total_items=total_items,
        settled_items=settled_items,
        mature_items=mature_items,
        failed_attempts=failed_attempts,
        friction_events=total_rej + retries + hook_errs,
        max_settled_since_best=max_settled_since_best,
        retired_submetric_wins_count=retired_submetric_wins_count,
        watchdog_reports_count=wd_count,
    )


def build_compact_inner_forensics(
    default_output_dir: Path,
    session_ref: str | None,
) -> dict[str, object] | None:
    """Extract objective metric progress, retired-win, protocol, cohort, and live-agent diagnostics."""
    if not session_ref or not session_ref.strip():
        return None
    with suppress(Exception):
        _, _, session_dir = resolve_inner_session_target(default_output_dir, session_ref.strip())
        if not session_dir.is_dir():
            return None
        full = build_trajectory_digest(session_dir)
        exp = full.get("explorations")
        usage = full.get("usage")
        if not isinstance(exp, dict) or not isinstance(usage, dict):
            return None
        return {
            "session_directory": str(session_dir),
            "usage": {
                k: usage.get(k)
                for k in (
                    "active_seconds",
                    "configured_resource_units",
                    "time_weighted_unit_utilization",
                    "total_turns",
                    "cost_usd",
                    "by_role",
                )
            },
            "metric_progress": exp.get("metric_progress", []),
            "retired_submetric_wins": exp.get("retired_submetric_wins", []),
            "ruler_and_protocol_forensics": exp.get("ruler_and_protocol_forensics", {}),
            "workflow_cohorts": exp.get("workflow_cohorts", []),
            "high_cost_or_retry_items": exp.get("high_cost_or_retry_items", []),
            "active_items": exp.get("active_items", []),
            "live_agents": full.get("live_agents", []),
            "tool_and_turn_friction": full.get("tool_and_turn_friction", {}),
        }
    return None
