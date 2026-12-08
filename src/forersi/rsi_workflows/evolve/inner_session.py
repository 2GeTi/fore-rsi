# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM multi-session anomaly monitor and full inner-session lifecycle controller.

`InnerSessionMonitor` watches one or more supervised Layer-1 session directories on disk with
zero LLM token spend, waking `Supervisor` immediately on `#0` baseline settlement (Hour-1 Ruler
Audit), first-wave live transcripts (Mid-Flight Code/Research Audit), retired sub-metric
near-winners, inner Watchdog publications, live overlay rollbacks, or session exits.
`control_inner_session` gives `Supervisor` complete runtime authority over inner workflows:
- `status`: O(1) disk & telemetry snapshot;
- `start`: headless `forersi run --detach` launch (with optional `--reference` inheritance);
- `steer`: live runtime modification (`role_quotas`, `experiment_resource_units`,
  `cancel_queued_experiments`) and agent/Watchdog reminders (`nudges`, `requested_directions`);
- `hot_switch`: live atomic `.workflow-switch` overlay activation with prior-workflow archival;
- `resume`: plain detached resume of a paused session, or experiment-draining `--workflow <dir>`
  reload with prior-workflow archival;
- `relaunch_with_reference`: clean detached relaunch inheriting `--reference`, curated `shared/`
  and `knowledge_base/` assets, and optional strongest-node `#0` seeding;
- `stop`: clean detached session stop.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Literal

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.rsi_workflows.default.reference_adoption import import_reference_knowledge
from forersi.ui.tui.tui_runner import sanitized_terminal_env
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.task import TASK_DIR_NAME, Task
from forersi.workflow_runtimes.trajectory_digest import (
    find_retired_submetric_wins,
    summarize_live_runtime_state,
    summarize_log_friction,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .archival import archive_prior_inner_workflow
from .preflight import preflight_workflow_directory

__all__ = [
    "DEFAULT_DRAIN_TIMEOUT_SECONDS",
    "InnerSessionAction",
    "InnerSessionMonitor",
    "InnerSessionSnapshot",
    "SwitchTier",
    "capture_inner_snapshot",
    "control_inner_session",
    "resolve_inner_session_target",
]

type SwitchTier = Literal["hot_switch", "resume_reload", "new_session"]
type InnerSessionAction = Literal[
    "status",
    "start",
    "stop",
    "steer",
    "hot_switch",
    "resume",
    "relaunch_with_reference",
    "switch",
]

MONITOR_POLL_SECONDS = 0.5
HOT_SWITCH_SETTLE_SECONDS = 6.0
STEER_RECEIPT_WAIT_SECONDS = 3.0
DEFAULT_DRAIN_TIMEOUT_SECONDS = 600.0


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


async def control_inner_session(
    action: InnerSessionAction,
    *,
    session_name: str,
    output_dir: Path,
    cache_dir: Path,
    outer_session_name: str,
    outer_session_dir: Path | None = None,
    workflow_spec: str | None = None,
    task_file: Path | None = None,
    harness: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    references: Sequence[str] = (),
    switch_tier: SwitchTier = "hot_switch",
    new_session_name: str | None = None,
    baseline_dir: Path | None = None,
    steer_target: str | None = None,
    steer_message: str | None = None,
    nudges: Mapping[str, str] | None = None,
    cancel_queued_experiments: Mapping[str, str] | None = None,
    requested_directions: Sequence[str] | None = None,
    role_quotas: Mapping[str, int | str] | None = None,
    role_allocations: Mapping[str, Sequence[Mapping[str, object]]] | None = None,
    experiment_resource_units: Mapping[str, str] | None = None,
    drain_active_experiments: bool = True,
    drain_timeout_seconds: float = DEFAULT_DRAIN_TIMEOUT_SECONDS,
    stop_previous: bool = True,
    seed_from_exploration_id: str | None = None,
) -> dict[str, object]:
    """Execute inner-workflow runtime operations owned by `Supervisor`.

    Action flows:
        `status`                  --> O(1) `InnerSessionSnapshot`
        `start`                   --> `forersi run --detach` (with optional `--reference`)
        `steer`                   --> runtime modification (`role_quotas`, `experiment_resource_units`,
                                      `cancel_queued_experiments`) + live reminders (`nudges`,
                                      `steer_target`+`steer_message`, `requested_directions`)
        `hot_switch`              --> preflight + archive prior inner workflow + `.workflow-switch`
        `resume`                  --> [no `workflow_spec`] `forersi resume --detach`
                                      [with `workflow_spec`] preflight + drain active GPU leases
                                      + archive prior inner workflow + `forersi stop`
                                      + `forersi resume --detach --workflow <dir>`
        `relaunch_with_reference` --> preflight + archive provenance + [optional `stop_previous`]
                                      + `forersi run --detach --session <new> --reference <old>`
                                      + carry `shared/` & `knowledge_base/` + optional `#0` seed
        `stop`                    --> `forersi stop`
    """
    clean_name, resolved_out, inner_dir = resolve_inner_session_target(output_dir, session_name)
    resolved_cache = cache_dir.resolve()
    resolved_outer_dir = (
        outer_session_dir.resolve()
        if outer_session_dir is not None
        else WorkflowRunner.session_directory(output_dir.resolve(), outer_session_name).resolve()
    )
    if inner_dir == resolved_outer_dir or (
        resolved_out == resolved_outer_dir.parent and clean_name == outer_session_name
    ):
        raise ValueError("Inner session cannot point to the outer evolution session itself.")

    effective_action: InnerSessionAction = action
    if action == "switch":
        if switch_tier == "hot_switch":
            effective_action = "hot_switch"
        elif switch_tier == "resume_reload":
            effective_action = "resume"
        else:
            effective_action = "relaunch_with_reference"

    if effective_action == "status":
        return capture_inner_snapshot(resolved_out, str(inner_dir)).to_dict()

    if effective_action == "steer":
        clean_target = (steer_target or "").strip()
        clean_msg = (steer_message or "").strip()
        has_packet = bool(
            (clean_target and clean_msg)
            or nudges
            or cancel_queued_experiments
            or requested_directions
            or role_quotas
            or role_allocations
            or experiment_resource_units
        )
        if not has_packet:
            raise ValueError(
                "`steer` requires (`steer_target` + `steer_message`) or at least one runtime "
                "modification / reminder directive (`nudges`, `cancel_queued_experiments`, "
                "`requested_directions`, `role_quotas`, `role_allocations`, `experiment_resource_units`)."
            )
        if not inner_dir.is_dir():
            raise ValueError(f"Target inner session {clean_name!r} does not exist at {inner_dir}.")
        runtime_dir = WorkflowRunner.runtime_directory(inner_dir)
        runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        steer_file = runtime_dir / ".supervisor-steer"
        receipt_file = runtime_dir / "supervisor_steer_receipt.json"
        req_id = uuid.uuid4().hex[:12]
        packet: dict[str, object] = {"request_id": req_id}
        if clean_target and clean_msg:
            packet["target"] = clean_target
            packet["message"] = clean_msg
        if nudges:
            packet["nudges"] = dict(nudges)
        if cancel_queued_experiments:
            packet["cancel_queued_experiments"] = dict(cancel_queued_experiments)
        if requested_directions:
            packet["requested_directions"] = list(requested_directions)
        if role_quotas:
            packet["role_quotas"] = dict(role_quotas)
        if role_allocations:
            packet["role_allocations"] = {
                role: [dict(entry) for entry in allocs]
                for role, allocs in role_allocations.items()
            }
        if experiment_resource_units:
            packet["experiment_resource_units"] = dict(experiment_resource_units)

        entry_line = json.dumps(packet, ensure_ascii=False)
        prior_text = steer_file.read_text(encoding="utf-8") if steer_file.is_file() else ""
        merged_lines = (
            f"{prior_text.rstrip()}\n{entry_line}\n" if prior_text.strip() else f"{entry_line}\n"
        )
        write_private_text(steer_file, merged_lines)

        snap = capture_inner_snapshot(resolved_out, str(inner_dir))
        consumed = False
        receipt: dict[str, object] | None = None
        if snap.state == "running":
            deadline = monotonic() + STEER_RECEIPT_WAIT_SECONDS
            while monotonic() < deadline:
                if not steer_file.exists():
                    consumed = True
                    if receipt_file.is_file():
                        with suppress(OSError, json.JSONDecodeError):
                            parsed = json.loads(receipt_file.read_text(encoding="utf-8"))
                            if isinstance(parsed, dict) and parsed.get("request_id") == req_id:
                                receipt = parsed
                                break
                await asyncio.sleep(0.05)
        return {
            "action": "steer",
            "session_name": clean_name,
            "session_directory": str(inner_dir),
            "consumed_live": consumed,
            "receipt": receipt,
            "snapshot": capture_inner_snapshot(resolved_out, str(inner_dir)).to_dict(),
        }

    if effective_action == "stop":
        snap = capture_inner_snapshot(resolved_out, str(inner_dir))
        if not snap.exists:
            return {"action": "stop", "session_name": clean_name, "status": "missing"}
        await run_forersi_cli(
            ["stop", "--session", clean_name, "--output-dir", str(resolved_out)]
        )
        return {
            "action": "stop",
            "session_name": clean_name,
            "session_directory": str(inner_dir),
            "snapshot": capture_inner_snapshot(resolved_out, str(inner_dir)).to_dict(),
        }

    if effective_action == "start":
        if not workflow_spec or not workflow_spec.strip():
            raise ValueError("`workflow_spec` is required when starting an inner session.")
        cmd = [
            "run",
            "--detach",
            "--session",
            clean_name,
            "--output-dir",
            str(resolved_out),
            "--cache-dir",
            str(resolved_cache),
            "--workflow",
            workflow_spec.strip(),
        ]
        if task_file is not None:
            cmd.extend(["--task", str(task_file.expanduser().resolve())])
        if harness:
            cmd.extend(["--harness", harness])
        if model:
            cmd.extend(["--model", model])
        if effort:
            cmd.extend(["--effort", effort])
        for ref in dict.fromkeys(r.strip() for r in references if r.strip()):
            cmd.extend(["--reference", ref])
        stdout = await run_forersi_cli(cmd)
        return {
            "action": "start",
            "session_name": clean_name,
            "session_directory": str(inner_dir),
            "stdout": stdout.strip(),
            "snapshot": capture_inner_snapshot(resolved_out, str(inner_dir)).to_dict(),
        }

    if effective_action == "resume" and (not workflow_spec or not workflow_spec.strip()):
        snap = capture_inner_snapshot(resolved_out, str(inner_dir))
        if not snap.exists:
            raise ValueError(f"Cannot `resume` missing session {clean_name!r}.")
        if snap.state == "running":
            return {
                "action": "resume",
                "mode": "already_running",
                "session_name": clean_name,
                "session_directory": str(inner_dir),
                "snapshot": snap.to_dict(),
            }
        cmd = [
            "resume",
            "--detach",
            "--session",
            clean_name,
            "--output-dir",
            str(resolved_out),
            "--cache-dir",
            str(resolved_cache),
        ]
        if model:
            cmd.extend(["--model", model])
        if effort:
            cmd.extend(["--effort", effort])
        stdout = await run_forersi_cli(cmd)
        return {
            "action": "resume",
            "mode": "plain_resume",
            "session_name": clean_name,
            "session_directory": str(inner_dir),
            "stdout": stdout.strip(),
            "snapshot": capture_inner_snapshot(resolved_out, str(inner_dir)).to_dict(),
        }

    if effective_action not in ("hot_switch", "resume", "relaunch_with_reference"):
        raise ValueError(f"Unsupported inner session action: {action!r}")

    if not workflow_spec or not workflow_spec.strip():
        raise ValueError(
            f"`workflow_spec` (workflow directory) is required for `{effective_action}`."
        )
    candidate_path = Path(workflow_spec.strip()).expanduser().resolve()
    replay_arg = str(inner_dir) if inner_dir.is_dir() else None
    preflight = await preflight_workflow_directory(
        str(candidate_path),
        baseline_dir=str(baseline_dir) if baseline_dir is not None else None,
        replay_session_path=replay_arg,
    )
    if not preflight.get("ok"):
        issues_txt = "; ".join(str(x) for x in preflight.get("issues", ()))  # type: ignore[arg-type]
        raise ValueError(
            f"Candidate workflow failed preflight before `{effective_action}`: {issues_txt}"
        )

    required_tier: SwitchTier = (
        "hot_switch"
        if effective_action == "hot_switch"
        else ("resume_reload" if effective_action == "resume" else "new_session")
    )
    allowed_tiers = preflight.get("compatible_switch_tiers", ())
    if isinstance(allowed_tiers, list) and required_tier not in allowed_tiers:
        raise ValueError(
            f"`{effective_action}` (`{required_tier}`) is incompatible with {candidate_path.name} "
            f"(compatible tiers: {allowed_tiers})."
        )

    if effective_action == "hot_switch":
        if not inner_dir.is_dir():
            raise ValueError(f"Target inner session {clean_name!r} does not exist at {inner_dir}.")
        archived_prior = archive_prior_inner_workflow(
            inner_dir,
            candidate_path,
            action="hot_switch",
        )
        runtime_dir = WorkflowRunner.runtime_directory(inner_dir)
        runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        switch_file = runtime_dir / ".workflow-switch"
        active_file = runtime_dir / "active_workflow.json"
        prior_mtime = active_file.stat().st_mtime_ns if active_file.is_file() else -1
        write_private_text(switch_file, f"{candidate_path}\n")

        snap = capture_inner_snapshot(resolved_out, str(inner_dir))
        if snap.state == "running":
            deadline = monotonic() + HOT_SWITCH_SETTLE_SECONDS
            while monotonic() < deadline:
                if not switch_file.exists() and active_file.is_file():
                    cur_mtime = active_file.stat().st_mtime_ns
                    if cur_mtime != prior_mtime:
                        break
                await asyncio.sleep(0.05)
            updated = capture_inner_snapshot(resolved_out, str(inner_dir))
            if updated.active_workflow_status in ("rolled_back", "rejected"):
                raise ValueError(
                    f"Live hot-switch {updated.active_workflow_status}: "
                    f"{updated.active_workflow_error or 'see inner runtime/workflow.log'}"
                )
            return {
                "action": "hot_switch",
                "tier": "hot_switch",
                "session_name": clean_name,
                "session_directory": str(inner_dir),
                "workflow_dir": str(candidate_path),
                "archived_prior_workflow": archived_prior,
                "snapshot": updated.to_dict(),
            }
        return {
            "action": "hot_switch",
            "tier": "hot_switch",
            "session_name": clean_name,
            "session_directory": str(inner_dir),
            "workflow_dir": str(candidate_path),
            "archived_prior_workflow": archived_prior,
            "queued_for_next_run": True,
            "snapshot": snap.to_dict(),
        }

    if effective_action == "resume":
        snap = capture_inner_snapshot(resolved_out, str(inner_dir))
        if not snap.exists:
            raise ValueError(f"Cannot `resume` missing session {clean_name!r}.")
        drained_seconds = 0.0
        if snap.state == "running":
            if (
                drain_active_experiments
                and snap.active_experiment_leases > 0
                and drain_timeout_seconds > 0
            ):
                drain_start = monotonic()
                drain_deadline = drain_start + float(drain_timeout_seconds)
                while monotonic() < drain_deadline:
                    cur = capture_inner_snapshot(resolved_out, str(inner_dir))
                    if cur.state != "running" or cur.active_experiment_leases <= 0:
                        break
                    await asyncio.sleep(1.0)
                drained_seconds = round(monotonic() - drain_start, 2)
            cur_before_stop = capture_inner_snapshot(resolved_out, str(inner_dir))
            if cur_before_stop.state == "running":
                await run_forersi_cli(
                    ["stop", "--session", clean_name, "--output-dir", str(resolved_out)]
                )
        archived_prior = archive_prior_inner_workflow(
            inner_dir,
            candidate_path,
            action="resume",
        )
        cmd = [
            "resume",
            "--detach",
            "--session",
            clean_name,
            "--output-dir",
            str(resolved_out),
            "--cache-dir",
            str(resolved_cache),
            "--workflow",
            str(candidate_path),
        ]
        if model:
            cmd.extend(["--model", model])
        if effort:
            cmd.extend(["--effort", effort])
        stdout = await run_forersi_cli(cmd)
        return {
            "action": "resume",
            "mode": "workflow_reload",
            "tier": "resume_reload",
            "session_name": clean_name,
            "session_directory": str(inner_dir),
            "workflow_dir": str(candidate_path),
            "archived_prior_workflow": archived_prior,
            "drained_experiment_seconds": drained_seconds,
            "stdout": stdout.strip(),
            "snapshot": capture_inner_snapshot(resolved_out, str(inner_dir)).to_dict(),
        }

    # `relaunch_with_reference`: selective strongest-node & curated-asset inheritance.
    raw_new = (new_session_name or "").strip()
    if not raw_new:
        raise ValueError(
            "`new_session_name` is required for `relaunch_with_reference` (`new_session`)."
        )
    target_new, new_out_dir, new_session_dir = resolve_inner_session_target(resolved_out, raw_new)
    if new_session_dir == resolved_outer_dir or (
        new_out_dir == resolved_outer_dir.parent and target_new == outer_session_name
    ):
        raise ValueError("`new_session_name` cannot equal the outer evolution session.")

    prev_snap = capture_inner_snapshot(resolved_out, str(inner_dir))
    archived_prior = (
        archive_prior_inner_workflow(
            inner_dir,
            candidate_path,
            action="relaunch_with_reference",
        )
        if inner_dir.is_dir()
        else None
    )
    if stop_previous and prev_snap.exists and prev_snap.state == "running":
        await run_forersi_cli(
            ["stop", "--session", clean_name, "--output-dir", str(resolved_out)]
        )

    if task_file is None and inner_dir.is_dir():
        prev_record: dict[str, object] | None = None
        with suppress(
            OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError
        ):
            prev_record = WorkflowRunner.read_workflow_session(inner_dir)
        saved_task = prev_record.get("task") if isinstance(prev_record, dict) else None
        if isinstance(saved_task, str) and Path(saved_task).is_file():
            task_file = Path(saved_task)
    if task_file is None:
        raise ValueError("`task_file` is required when launching `relaunch_with_reference`.")

    merged_refs = list(references)
    if inner_dir.is_dir():
        ref_token = clean_name if new_out_dir == resolved_out else str(inner_dir)
        if ref_token not in merged_refs:
            merged_refs.insert(0, ref_token)

    seed_info = resolve_seed_inheritance(inner_dir, seed_from_exploration_id)
    started = await control_inner_session(
        "start",
        session_name=str(new_session_dir),
        output_dir=new_out_dir,
        cache_dir=resolved_cache,
        outer_session_name=outer_session_name,
        outer_session_dir=resolved_outer_dir,
        workflow_spec=str(candidate_path),
        task_file=task_file,
        harness=harness,
        model=model,
        effort=effort,
        references=merged_refs,
    )
    carried_assets = carry_curated_inner_assets(inner_dir, new_session_dir)
    if seed_info is not None:
        with suppress(Exception):
            await control_inner_session(
                "steer",
                session_name=str(new_session_dir),
                output_dir=new_out_dir,
                cache_dir=resolved_cache,
                outer_session_name=outer_session_name,
                outer_session_dir=resolved_outer_dir,
                steer_target="all_explorers",
                steer_message=(
                    f"Selective inheritance from `{clean_name}` node `#{seed_info['id']}` "
                    f"(`{seed_info['name']}`, checkout `{seed_info['workspace']}`): adopt or seed "
                    "`#0` directly from this verified strongest foundation without cold-start re-profiling."
                ),
            )
    return {
        **started,
        "action": "relaunch_with_reference",
        "tier": "new_session",
        "superseded_session": clean_name,
        "stopped_previous": bool(stop_previous and prev_snap.state == "running"),
        "archived_prior_workflow": archived_prior,
        "carried_assets": carried_assets,
        "seed_exploration": seed_info,
    }


def resolve_seed_inheritance(
    source_session_dir: Path,
    seed_exploration_id: str | None,
) -> dict[str, str] | None:
    """Resolve `seed_exploration_id`'s metadata and workspace path inside `source_session_dir`."""
    if not seed_exploration_id or not seed_exploration_id.strip() or not source_session_dir.is_dir():
        return None
    db_file = source_session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if not db_file.is_file():
        raise ValueError(
            f"Cannot inherit node #{seed_exploration_id}: {source_session_dir} has no ExplorationPool."
        )
    pool = ExplorationPool(source_session_dir, read_only=True)
    try:
        item = pool.get(seed_exploration_id.strip())
    except FileNotFoundError as error:
        raise ValueError(
            f"Seed exploration #{seed_exploration_id} does not exist in {source_session_dir.name}."
        ) from error
    return {
        "id": item.exploration_id or seed_exploration_id.strip(),
        "name": item.name,
        "status": item.status,
        "workspace": str(item.code_workspace_path or ""),
    }


def carry_curated_inner_assets(
    source_session_dir: Path, dest_session_dir: Path
) -> dict[str, object]:
    """Carry reusable `shared/` profiles/runbooks and session `knowledge_base/` into `dest_session_dir`."""
    copied_shared: list[str] = []
    imported_kb = 0
    if not source_session_dir.is_dir() or not dest_session_dir.is_dir():
        return {"shared_docs": copied_shared, "knowledge_entries": imported_kb}

    src_shared = source_session_dir / "shared"
    dst_shared = dest_session_dir / "shared"
    if src_shared.is_dir():
        dst_shared.mkdir(mode=0o700, parents=True, exist_ok=True)
        for doc in sorted(src_shared.iterdir()):
            if (
                doc.is_file()
                and not doc.is_symlink()
                and doc.name != "workflow_profile.md"
                and not (dst_shared / doc.name).exists()
            ):
                shutil.copy2(doc, dst_shared / doc.name)
                copied_shared.append(doc.name)

    with suppress(Exception):
        imported_kb = import_reference_knowledge(
            source_session_dir,
            KnowledgeBase(dest_session_dir),
        )
    return {"shared_docs": copied_shared, "knowledge_entries": imported_kb}


async def run_forersi_cli(arguments: Sequence[str]) -> str:
    """Invoke `python -P -m forersi <arguments>` headlessly with UTF-8 pipes and stripped outer env."""
    env = sanitized_terminal_env(strip_forersi_pane=True) or dict(os.environ)
    env["PYTHONUTF8"] = "1"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",
        "-m",
        "forersi",
        *arguments,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        creationflags=creationflags,
    )
    stdout_bytes, stderr_bytes = await proc.communicate()
    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        detail = stderr_text.strip() or stdout_text.strip() or f"exit status {proc.returncode}"
        raise RuntimeError(f"`forersi {' '.join(arguments)}` failed: {detail}")
    return stdout_text
