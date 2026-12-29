# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-idle-token anomaly monitor, throughput circuit breakers, and adaptive horizon derivation."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage.store import stat_sig
from forersi.agent_runtimes.usage.summary import SessionUsageSummary, collect_session_usage
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    DatabaseCommitToken,
    ExplorationItem,
    ExplorationPool,
    SessionProgress,
    database_commit_token,
    is_unprobed_draft_retirement,
    item_settlement_order_key,
)
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import CHECKPOINT_FILENAME
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_latest_task_revision,
    resolve_effective_watchdog_interval_seconds,
)
from forersi.workflow_runtimes.knowledge.shared_docs import SHARED_DIR_NAME
from forersi.workflow_runtimes.monitoring.activity_pulse import (
    MemberInFlightPulse,
    load_agent_states_payload,
    read_agent_state_rows,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    ProportionalPacingSnapshot,
    compute_proportional_pacing,
    resolve_session_proportional_pacing,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    derive_session_checkin_horizon_seconds,
    read_active_explorer_slot_count,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    collect_watchdog_poll_metrics,
    resolve_deterministic_fault_reason,
    summarize_idle_eval_units,
)
from forersi.workflow_runtimes.runtime.session_records import read_workflow_session
from forersi.workflow_runtimes.state_graph import discover_workflow_state_graphs
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workspaces.reclamation import (
    DEFAULT_CRITICAL_DISK_FREE_GIB,
    inspect_workspace_disk_waterline,
    reclaim_retired_workspaces,
)

from .checkpoint import (
    build_inflight_criteria,
    compute_pool_anomaly_streaks,
    member_matches_policy_list,
    normalize_watchdog_member_key,
)
from .tools import resolve_target_workflow_definition

if TYPE_CHECKING:
    from .workflow import SidecarWatchdogWorkflow

WATCHDOG_CAUSAL_RESET_FILENAME = ".watchdog-causal-reset"
MAX_WATCHDOG_CHECKIN_SECONDS = 1800
ANOMALY_POLL_SECONDS = 2.0
_TELEMETRY_REFRESH_SECONDS = 5.0
_DISK_CHECK_REFRESH_SECONDS = 15.0
_IDLE_QUEUE_LAUNCH_GRACE_SECONDS = 90

__all__ = [
    "ANOMALY_POLL_SECONDS",
    "MAX_WATCHDOG_CHECKIN_SECONDS",
    "WATCHDOG_CAUSAL_RESET_FILENAME",
    "cap_watchdog_checkin_horizon",
    "compute_idle_empty_hardware_grace_seconds",
    "derive_watchdog_checkin_horizon_seconds",
    "resolve_edit_exempt_target_roles",
    "resolve_target_reset_origin_steps",
    "wait_for_watchdog_anomaly",
]


@dataclass(slots=True)
class _InnerPollState:
    """Last confirmed pool/usage state cached for one managed inner session."""

    usage_mono: float = 0.0
    pool_token: DatabaseCommitToken | None = None
    states_sig: tuple[int, int] | None = None
    usage: SessionUsageSummary = field(default_factory=SessionUsageSummary)
    items: tuple[ExplorationItem, ...] = ()
    blocker: str = ""


@dataclass(slots=True)
class _WatchdogPollCache:
    """Per-sleep-window cache retaining the last confirmed snapshots and throttled telemetry."""

    last_pool_token: DatabaseCommitToken | None = None
    last_states_sig: tuple[int, int] | None = None
    items: tuple[ExplorationItem, ...] = ()
    blocker: str = ""
    usage: SessionUsageSummary = field(default_factory=SessionUsageSummary)
    last_usage_mono: float = 0.0
    q_metrics: dict[str, int | float | str] | None = None
    cost_budget_usd: float | None = None
    last_metrics_mono: float = 0.0
    disk_status: tuple[float, str] | None = None
    last_disk_mono: float = 0.0
    last_streak_key: tuple[object, ...] | None = None
    last_inner_streak_key: tuple[object, ...] | None = None
    inner_states: dict[Path, _InnerPollState] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PoolSnapshotRead:
    """Result of one commit-token-checked read-only pool snapshot attempt."""

    token: DatabaseCommitToken | None = None
    items: tuple[ExplorationItem, ...] = ()
    progress: SessionProgress = field(default_factory=SessionProgress)
    read_ok: bool = True
    write_race: bool = False


@dataclass(frozen=True, slots=True)
class _InitialPollSeed:
    """Initial baseline snapshot gathered on a worker thread before entering the poll loop."""

    pool_read: _PoolSnapshotRead
    states_sig: tuple[int, int] | None
    usage: SessionUsageSummary
    pulses: tuple[MemberInFlightPulse, ...]
    inner_dir: Path | None
    inner_pool_read: _PoolSnapshotRead | None
    inner_states_sig: tuple[int, int] | None
    inner_usage: SessionUsageSummary | None
    inner_pulses: tuple[MemberInFlightPulse, ...]
    reset_origins: frozenset[str]
    seeded_mono: float


@dataclass(frozen=True, slots=True)
class _TargetPollSnapshot:
    """Single-tick off-thread snapshot for the monitored target session."""

    pool_read_ok: bool
    pool_write_race: bool
    pool_token: DatabaseCommitToken | None
    states_sig: tuple[int, int] | None
    state_rows: list[dict[str, object]]
    items: tuple[ExplorationItem, ...]
    blocker: str
    usage: SessionUsageSummary
    usage_refreshed: bool
    pulses: tuple[MemberInFlightPulse, ...]
    inner_dir: Path | None
    has_causal_reset: bool
    target_profile_ready: bool
    experiment_runbook_ready: bool
    landmarks_sig: tuple[int, int] | None
    ckpt_sig: tuple[int, int] | None
    task_dir_sig: tuple[int, int] | None
    q_metrics: dict[str, int | float | str] | None
    cost_budget_usd: float | None
    metrics_refreshed: bool
    disk_checked: bool
    poll_mono: float


@dataclass(frozen=True, slots=True)
class _InnerPollSnapshot:
    """Single-tick off-thread snapshot for a Layer-2 managed inner session."""

    wd_state: str
    live: bool
    pool_read_ok: bool
    pool_write_race: bool
    pool_token: DatabaseCommitToken | None
    states_sig: tuple[int, int] | None
    landmarks_sig: tuple[int, int] | None
    ckpt_sig: tuple[int, int] | None
    task_dir_sig: tuple[int, int] | None
    items: tuple[ExplorationItem, ...]
    blocker: str
    det_fault_reason: str
    pulses: tuple[MemberInFlightPulse, ...]
    idle_units: tuple[int, int]
    usage: SessionUsageSummary | None
    usage_refreshed: bool
    poll_mono: float


def _read_session_pool_snapshot(
    session_dir: Path,
    *,
    attached_pool: ExplorationPool | None = None,
) -> _PoolSnapshotRead:
    """Read `(token, items, progress, read_ok, write_race)` via the commit-token-cached read-only pool path."""
    db_path = session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    token = database_commit_token(db_path)
    if token is None:
        return _PoolSnapshotRead()
    try:
        pool = (
            attached_pool
            if attached_pool is not None
            else ExplorationPool(session_dir, read_only=True)
        )
        items, progress = pool.read_progress()
    except (OSError, ValueError, sqlite3.Error):
        return _PoolSnapshotRead(token=None, read_ok=False)
    post_token = database_commit_token(db_path)
    items_tuple = tuple(items)
    if post_token is None or post_token != token:
        return _PoolSnapshotRead(
            token=None,
            items=items_tuple,
            progress=progress,
            read_ok=True,
            write_race=True,
        )
    return _PoolSnapshotRead(
        token=post_token,
        items=items_tuple,
        progress=progress,
        read_ok=True,
        write_race=False,
    )


async def wait_for_watchdog_anomaly(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
) -> tuple[list[str], tuple[MemberInFlightPulse, ...]]:
    """Sleep at 0 LLM tokens until a causal milestone, hard pulse anomaly, or scheduled check-in.

    Called by `run_watchdog_loop` between audit turns. Wakes immediately on explicit `asyncio.Event`
    signals (`watchdog_wake`, `operator_interrupt`, `quota_changed`, `stop_requested`) while
    polling disk at `ANOMALY_POLL_SECONDS` with commit-token-cached pool reads and throttled
    usage/budget/disk refreshes (`_TELEMETRY_REFRESH_SECONDS`, `_DISK_CHECK_REFRESH_SECONDS`):

        seed InFlightPulseMonitor baseline --> poll every `ANOMALY_POLL_SECONDS` (or wake on Event)
            +-- [quiet window active] --> buffer routine intent/single-park/single-settle pulses
            +-- [Priority-0 circuit breaker or scheduled horizon due] --> flush deferred & return
            +-> [workflow stopping] --> return `([], ())`
    """
    parent = workflow.attached_parent
    pulse_monitor = workflow.target_monitor.pulse_monitor
    resolved_target = target_dir.resolve()
    session_key = str(resolved_target)
    parent_pool: ExplorationPool | None = (
        parent.exploration_pool
        if (
            parent is not None
            and isinstance(getattr(parent, "exploration_pool", None), ExplorationPool)
            and parent.session_directory.resolve() == resolved_target
        )
        else None
    )

    def _seed_initial_state() -> _InitialPollSeed:
        seeded_mono = time.monotonic()
        init_pool = _read_session_pool_snapshot(target_dir, attached_pool=parent_pool)
        init_states_sig = stat_sig(
            target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        )
        init_states_payload = load_agent_states_payload(target_dir)
        init_rows = read_agent_state_rows(target_dir)
        init_usage = collect_session_usage(target_dir, items=init_pool.items)
        init_pulses = pulse_monitor.sample_session(
            target_dir,
            live_agents=init_rows,
            items=init_pool.items,
            states_payload=init_states_payload,
            usage_summary=init_usage,
        )
        init_inner_dir = workflow.resolve_managed_inner_session_dir(target_dir)
        init_inner_pool: _PoolSnapshotRead | None = None
        init_inner_states_sig: tuple[int, int] | None = None
        init_inner_usage: SessionUsageSummary | None = None
        init_inner_pulses: tuple[MemberInFlightPulse, ...] = ()
        if init_inner_dir is not None:
            init_inner_pool = _read_session_pool_snapshot(init_inner_dir)
            init_inner_states_sig = stat_sig(
                init_inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
            )
            init_inner_payload = load_agent_states_payload(init_inner_dir)
            init_inner_rows = read_agent_state_rows(init_inner_dir)
            init_inner_usage = collect_session_usage(init_inner_dir, items=init_inner_pool.items)
            init_inner_pulses = pulse_monitor.sample_session(
                init_inner_dir,
                live_agents=init_inner_rows,
                items=init_inner_pool.items,
                states_payload=init_inner_payload,
                usage_summary=init_inner_usage,
            )
        reset_origins = (
            resolve_target_reset_origin_steps(workflow, target_dir)
            if parent is None
            else frozenset()
        )
        return _InitialPollSeed(
            pool_read=init_pool,
            states_sig=init_states_sig,
            usage=init_usage,
            pulses=init_pulses,
            inner_dir=init_inner_dir,
            inner_pool_read=init_inner_pool,
            inner_states_sig=init_inner_states_sig,
            inner_usage=init_inner_usage,
            inner_pulses=init_inner_pulses,
            reset_origins=reset_origins,
            seeded_mono=seeded_mono,
        )

    seed = await asyncio.to_thread(_seed_initial_state)
    target_reset_origins = seed.reset_origins
    pulse_monitor.seed_baseline(session_key, seed.pulses)
    seeded_inner_keys: set[str] = set()
    init_inner_states: dict[Path, _InnerPollState] = {}
    if seed.inner_dir is not None:
        resolved_init_inner = seed.inner_dir.resolve()
        inner_key = str(resolved_init_inner)
        pulse_monitor.seed_baseline(inner_key, seed.inner_pulses)
        seeded_inner_keys.add(inner_key)
        if seed.inner_pool_read is not None and seed.inner_pool_read.read_ok:
            init_inner_states[resolved_init_inner] = _InnerPollState(
                usage_mono=seed.seeded_mono,
                pool_token=(
                    seed.inner_pool_read.token if not seed.inner_pool_read.write_race else None
                ),
                states_sig=seed.inner_states_sig if not seed.inner_pool_read.write_race else None,
                usage=seed.inner_usage or SessionUsageSummary(),
                items=seed.inner_pool_read.items,
                blocker=(seed.inner_pool_read.progress.experiment_blocker or "").strip(),
            )

    init_pool_stable = seed.pool_read.read_ok and not seed.pool_read.write_race
    poll_cache = _WatchdogPollCache(
        last_pool_token=seed.pool_read.token if init_pool_stable else None,
        last_states_sig=seed.states_sig if init_pool_stable else None,
        items=seed.pool_read.items if seed.pool_read.read_ok else (),
        blocker=(
            (seed.pool_read.progress.experiment_blocker or "").strip()
            if seed.pool_read.read_ok
            else ""
        ),
        usage=seed.usage,
        last_usage_mono=seed.seeded_mono,
        inner_states=init_inner_states,
    )
    woke_by_signal = False

    def _poll_target_snapshot(*, explicit_wake: bool) -> _TargetPollSnapshot:
        now_mono = time.monotonic()
        inner_candidate = workflow.resolve_managed_inner_session_dir(target_dir)
        pool_read = _read_session_pool_snapshot(target_dir, attached_pool=parent_pool)
        cur_read_ok = pool_read.read_ok
        cur_write_race = pool_read.write_race
        cur_token = pool_read.token
        # Retain the last confirmed snapshot on transient read failures so fake `items=()` never
        # leaks downstream into `sample_session`, single-slot park buffering, or horizon capping.
        cur_items = pool_read.items if cur_read_ok else poll_cache.items
        cur_blocker = (
            (pool_read.progress.experiment_blocker or "").strip()
            if cur_read_ok
            else poll_cache.blocker
        )
        runtime_dir = target_dir / WorkflowConfig.RUNTIME_DIR_NAME
        cur_states_sig = stat_sig(runtime_dir / "agent_states.json")
        cur_ckpt_sig = stat_sig(
            runtime_dir / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME / CHECKPOINT_FILENAME
        )
        cur_task_dir_sig = stat_sig(runtime_dir / "task")
        cur_states_payload = load_agent_states_payload(target_dir)
        cur_state_rows = read_agent_state_rows(target_dir)
        changed = cur_read_ok and (
            cur_write_race
            or cur_token != poll_cache.last_pool_token
            or cur_states_sig != poll_cache.last_states_sig
        )
        need_usage = cur_read_ok and (
            changed
            or explicit_wake
            or (now_mono - poll_cache.last_usage_mono) >= _TELEMETRY_REFRESH_SECONDS
        )
        cur_usage = (
            collect_session_usage(target_dir, items=cur_items) if need_usage else poll_cache.usage
        )
        cur_pulses = pulse_monitor.sample_session(
            target_dir,
            live_agents=cur_state_rows,
            items=cur_items,
            states_payload=cur_states_payload,
            usage_summary=cur_usage,
        )
        causal_reset_present = (runtime_dir / WATCHDOG_CAUSAL_RESET_FILENAME).is_file()
        shared_root = target_dir / SHARED_DIR_NAME
        profile_ready = (shared_root / "target_profile.md").is_file()
        runbook_ready = (shared_root / "experiment_runbook.md").is_file()
        landmarks_sig = stat_sig(shared_root / "reference_landmarks.json")

        cur_metrics: dict[str, int | float | str] | None
        cur_cost_budget: float | None
        metrics_refreshed = False
        disk_checked = False
        if not cur_read_ok:
            cur_metrics = poll_cache.q_metrics
            cur_cost_budget = poll_cache.cost_budget_usd
        elif cur_items or cur_pulses:
            need_metrics = (
                poll_cache.q_metrics is None
                or need_usage
                or (now_mono - poll_cache.last_metrics_mono) >= _TELEMETRY_REFRESH_SECONDS
            )
            if need_metrics:
                disk_checked = (
                    poll_cache.disk_status is None
                    or (now_mono - poll_cache.last_disk_mono) >= _DISK_CHECK_REFRESH_SECONDS
                )
                cur_metrics, cur_cost_budget = collect_watchdog_poll_metrics(
                    target_dir,
                    items=cur_items,
                    states_payload=cur_states_payload,
                    usage=cur_usage,
                    companion_session_directory=inner_candidate,
                    check_disk=disk_checked,
                    cached_disk_status=poll_cache.disk_status,
                )
                metrics_refreshed = True
            else:
                cur_metrics = poll_cache.q_metrics
                cur_cost_budget = poll_cache.cost_budget_usd
        else:
            cur_metrics = None
            cur_cost_budget = None

        return _TargetPollSnapshot(
            pool_read_ok=cur_read_ok,
            pool_write_race=cur_write_race,
            pool_token=cur_token,
            states_sig=cur_states_sig,
            state_rows=cur_state_rows,
            items=cur_items,
            blocker=cur_blocker,
            usage=cur_usage,
            usage_refreshed=need_usage,
            pulses=cur_pulses,
            inner_dir=inner_candidate,
            has_causal_reset=causal_reset_present,
            target_profile_ready=profile_ready,
            experiment_runbook_ready=runbook_ready,
            landmarks_sig=landmarks_sig,
            ckpt_sig=cur_ckpt_sig,
            task_dir_sig=cur_task_dir_sig,
            q_metrics=cur_metrics,
            cost_budget_usd=cur_cost_budget,
            metrics_refreshed=metrics_refreshed,
            disk_checked=disk_checked,
            poll_mono=now_mono,
        )

    def _poll_inner_snapshot(
        inner_root: Path,
        inner_resolved: Path,
        *,
        explicit_wake: bool,
    ) -> _InnerPollSnapshot:
        now_inner_mono = time.monotonic()
        wd_snap = workflow.target_monitor.snapshot(
            str(inner_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / "sidecar-watchdog")
        )
        wd_state = wd_snap.state if (wd_snap and wd_snap.exists) else ""
        has_own_wd = wd_state == WorkflowState.RUNNING.value
        live_snap = workflow.target_monitor.snapshot(str(inner_root))
        live_flag = bool(live_snap and live_snap.state == WorkflowState.RUNNING.value)

        prev_inner = poll_cache.inner_states.get(inner_resolved)
        i_pool = _read_session_pool_snapshot(inner_root)
        i_read_ok = i_pool.read_ok
        i_write_race = i_pool.write_race
        i_token = i_pool.token
        i_items = (
            i_pool.items if i_read_ok else (prev_inner.items if prev_inner is not None else ())
        )
        i_blocker = (
            (i_pool.progress.experiment_blocker or "").strip()
            if i_read_ok
            else (prev_inner.blocker if prev_inner is not None else "")
        )
        i_runtime = inner_root / WorkflowConfig.RUNTIME_DIR_NAME
        i_states_sig = stat_sig(i_runtime / "agent_states.json")
        i_ckpt_sig = stat_sig(
            i_runtime / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME / CHECKPOINT_FILENAME
        )
        i_task_dir_sig = stat_sig(i_runtime / "task")
        i_landmarks_sig = stat_sig(inner_root / SHARED_DIR_NAME / "reference_landmarks.json")
        i_pulses: tuple[MemberInFlightPulse, ...] = ()
        i_idle_units: tuple[int, int] = (0, 0)
        i_usage: SessionUsageSummary | None = None
        i_det_fault = ""
        need_i_usage = False
        if not has_own_wd:
            need_i_usage = i_read_ok and (
                prev_inner is None
                or i_write_race
                or prev_inner.pool_token != i_token
                or prev_inner.states_sig != i_states_sig
                or explicit_wake
                or (now_inner_mono - prev_inner.usage_mono) >= _TELEMETRY_REFRESH_SECONDS
            )
            if need_i_usage:
                i_usage = collect_session_usage(inner_root, items=i_items)
            elif prev_inner is not None:
                i_usage = prev_inner.usage
            else:
                i_usage = SessionUsageSummary()
            i_states_payload = load_agent_states_payload(inner_root)
            i_ckpt_data: Mapping[str, object] | None = None
            if not isinstance(i_states_payload, Mapping) or (
                "deterministic_fault_reason" not in i_states_payload
            ):
                i_ckpt_file = (
                    i_runtime / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME / CHECKPOINT_FILENAME
                )
                if i_ckpt_file.is_file():
                    with suppress(OSError, json.JSONDecodeError, UnicodeDecodeError):
                        parsed_ckpt = json.loads(i_ckpt_file.read_text(encoding="utf-8"))
                        if isinstance(parsed_ckpt, Mapping):
                            i_ckpt_data = parsed_ckpt
            i_det_fault = resolve_deterministic_fault_reason(
                states_payload=i_states_payload,
                checkpoint_data=i_ckpt_data,
            )
            i_rows = read_agent_state_rows(inner_root)
            i_pulses = pulse_monitor.sample_session(
                inner_root,
                live_agents=i_rows,
                items=i_items,
                states_payload=i_states_payload,
                usage_summary=i_usage,
            )
            if i_items:
                i_foundation_ready = bool(
                    (inner_root / SHARED_DIR_NAME / "target_profile.md").is_file()
                    or any(
                        it.exploration_id == BASELINE_ID and it.status in ("mature", "retired")
                        for it in i_items
                    )
                )
                i_idle_units = summarize_idle_eval_units(
                    inner_root,
                    items=i_items,
                    states_payload=i_states_payload,
                    foundation_ready=i_foundation_ready,
                )
        return _InnerPollSnapshot(
            wd_state=wd_state,
            live=live_flag,
            pool_read_ok=i_read_ok,
            pool_write_race=i_write_race,
            pool_token=i_token,
            states_sig=i_states_sig,
            landmarks_sig=i_landmarks_sig,
            ckpt_sig=i_ckpt_sig,
            task_dir_sig=i_task_dir_sig,
            items=i_items,
            blocker=i_blocker,
            det_fault_reason=i_det_fault,
            pulses=i_pulses,
            idle_units=i_idle_units,
            usage=i_usage,
            usage_refreshed=need_i_usage,
            poll_mono=now_inner_mono,
        )

    while (
        not workflow.shutting_down
        and not workflow.attached_close_event.is_set()
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        if parent is not None:
            await workflow.sync_from_attached_parent()
            if (
                workflow.shutting_down
                or workflow.attached_close_event.is_set()
                or workflow.stop_requested.is_set()
                or workflow.task.should_stop
                or parent.shutting_down
                or parent.stop_requested.is_set()
                or parent.task.should_stop
            ):
                return [], ()

        now_wall = time.time()
        ckpt = workflow.checkpoint
        policy = ckpt.wake_policy
        if ckpt.quiet_until_epoch is not None and now_wall >= ckpt.quiet_until_epoch:
            ckpt.quiet_until_epoch = None
        in_quiet_window = ckpt.quiet_until_epoch is not None and now_wall < ckpt.quiet_until_epoch

        reasons: list[str] = []
        incoming_explicit = list(ckpt.pending_wake_reasons)
        ckpt.pending_wake_reasons.clear()
        urgent_explicit = set(ckpt.pending_urgent_wake_reasons)
        ckpt.pending_urgent_wake_reasons.clear()

        if parent is not None:
            if callable(consume_urgent := getattr(parent, "consume_watchdog_urgent_reasons", None)):
                urgent_explicit.update(consume_urgent())
            if callable(consume_fn := getattr(parent, "consume_watchdog_wake_reasons", None)):
                incoming_explicit.extend(consume_fn())

        has_explicit_wake = woke_by_signal or bool(
            incoming_explicit or urgent_explicit or ckpt.pending_feedback
        )
        woke_by_signal = False

        snap = await asyncio.to_thread(_poll_target_snapshot, explicit_wake=has_explicit_wake)
        state_rows = snap.state_rows
        items = snap.items
        pulses = snap.pulses
        inner_dir = snap.inner_dir
        q_metrics = snap.q_metrics
        cost_budget_usd = snap.cost_budget_usd
        if snap.pool_read_ok:
            poll_cache.items = snap.items
            poll_cache.blocker = snap.blocker
            if not snap.pool_write_race:
                poll_cache.last_pool_token = snap.pool_token
                poll_cache.last_states_sig = snap.states_sig
            poll_cache.usage = snap.usage
            if snap.usage_refreshed:
                poll_cache.last_usage_mono = snap.poll_mono
            if snap.metrics_refreshed and q_metrics is not None:
                poll_cache.q_metrics = q_metrics
                poll_cache.cost_budget_usd = cost_budget_usd
                poll_cache.last_metrics_mono = snap.poll_mono
                if snap.disk_checked:
                    raw_fg = q_metrics.get("disk_free_gib")
                    poll_cache.disk_status = (
                        float(raw_fg)
                        if isinstance(raw_fg, int | float) and not isinstance(raw_fg, bool)
                        else -1.0,
                        str(q_metrics.get("disk_waterline") or "ok"),
                    )
                    poll_cache.last_disk_mono = snap.poll_mono
            elif q_metrics is None:
                poll_cache.q_metrics = None
                poll_cache.cost_budget_usd = None

        for explicit_reason in incoming_explicit:
            cleaned = explicit_reason.strip()
            if not cleaned:
                continue
            is_urgent = cleaned in urgent_explicit or "all_explorer_slots_parked" in cleaned
            if cleaned in ("operator_intent_updated", "task_revision_updated"):
                if is_urgent or (policy.wake_on_intent_update and not in_quiet_window):
                    reasons.append(cleaned)
                elif cleaned not in ckpt.deferred_wake_reasons:
                    ckpt.deferred_wake_reasons.append(cleaned)
            elif cleaned.startswith("explorer_reported_no_viable_direction(") and not is_urgent:
                parked_member = _extract_parked_member(cleaned)
                if parked_member and member_matches_policy_list(
                    parked_member, policy.focus_members
                ):
                    reasons.append(cleaned)
                elif in_quiet_window or _should_buffer_single_slot_park(
                    target_dir,
                    state_rows=state_rows,
                    pulses=pulses,
                    items=items,
                    deferred_reasons=ckpt.deferred_wake_reasons,
                    incoming_member=parked_member,
                ):
                    _coalesce_deferred_park_reason(
                        ckpt.deferred_wake_reasons,
                        cleaned,
                        parked_member=parked_member,
                    )
                else:
                    reasons.append(cleaned)
            else:
                reasons.append(cleaned)

        if not in_quiet_window:
            if policy.wake_on_intent_update:
                for intent_reason in ("operator_intent_updated", "task_revision_updated"):
                    if intent_reason in ckpt.deferred_wake_reasons:
                        ckpt.deferred_wake_reasons.remove(intent_reason)
                        reasons.append(intent_reason)
            buffered_parks = [
                r
                for r in ckpt.deferred_wake_reasons
                if r.startswith("explorer_reported_no_viable_direction(")
            ]
            if buffered_parks and not _should_buffer_single_slot_park(
                target_dir,
                state_rows=state_rows,
                pulses=pulses,
                items=items,
                deferred_reasons=ckpt.deferred_wake_reasons,
                incoming_member="",
            ):
                for r in buffered_parks:
                    ckpt.deferred_wake_reasons.remove(r)
                    reasons.append(r)

        if ckpt.pending_feedback and not any(
            r in ("operator_steering", "coordinator_followup_direction") for r in reasons
        ):
            reasons.append("operator_steering")
        if snap.has_causal_reset:
            reasons.append("outer_rsi_causal_watchdog_reset")

        exempt_roles = resolve_edit_exempt_target_roles(
            workflow,
            target_dir=target_dir,
            inner_dir=inner_dir,
        )
        effective_criteria = build_inflight_criteria(policy)
        suppressed_members = ckpt.resolve_suppressed_routine_members(
            pulses,
            in_quiet_window=in_quiet_window,
        )
        pacing = _pacing_from_telemetry_metrics(q_metrics)
        baseline_settled_now = bool(
            ckpt.seen_baseline_settled
            or any(
                it.exploration_id == BASELINE_ID and it.status in ("mature", "retired")
                for it in items
            )
        )
        cold_start_baseline = _is_cold_start_baseline(parent, target_dir)
        pre_baseline_cold_start = bool(
            cold_start_baseline and not baseline_settled_now and inner_dir is None
        )
        if pre_baseline_cold_start:
            # During initial `#0` bring-up, mute routine churn/unprobed-write pulse wakeups so cold
            # start reaches `#0` uninterrupted; Priority-0 hard tool-error streaks, idle-units-with-
            # queue, pool blockers, disk watermarks, and operator steering remain fully active.
            suppressed_members = frozenset(
                {
                    *suppressed_members,
                    *(
                        p.member
                        for p in pulses
                        if not member_matches_policy_list(p.member, policy.focus_members)
                    ),
                }
            )
        target_foundation_ready = bool(
            baseline_settled_now or ckpt.seen_target_profile_ready or snap.target_profile_ready
        )
        reasons.extend(
            pulse_monitor.evaluate_wakeup_signals(
                session_key,
                pulses,
                criteria=effective_criteria,
                exempt_edit_roles=exempt_roles,
                suppress_routine_members=suppressed_members,
                idle_eval_units=_resolve_idle_eval_units(
                    q_metrics, foundation_ready=target_foundation_ready
                ),
            )
        )

        zero_probe_tokens = int(policy.high_spend_zero_probe_tokens)
        stall_threshold = max(1, int(policy.frontier_stall_threshold))
        for pulse in pulses:
            role_name = (pulse.role or "").strip()
            if (
                role_name.lower() == "coordinator"
                or pulse.member.endswith("/coordinator")
                or (role_name and role_name in exempt_roles)
            ):
                continue
            tx_key = (pulse.member, pulse.transcript_path or "")
            if pulse.exec_calls > 0:
                workflow.alerted_zero_probe_keys.discard(tx_key)
            elif (
                zero_probe_tokens > 0
                and pulse.member not in suppressed_members
                and pulse.write_calls >= 4
                and pulse.active_tokens >= zero_probe_tokens
                and tx_key not in workflow.alerted_zero_probe_keys
            ):
                workflow.alerted_zero_probe_keys.add(tx_key)
                reasons.append(
                    f"inflight_zero_probe_high_spend({pulse.member},tokens={pulse.active_tokens},writes={pulse.write_calls})"
                )

        # Stage: Priority-0 evaluation throughput, idle-unit, & structural imbalance circuit breakers (never muted).
        if q_metrics is not None:
            active_leases_count = 0
            if parent is not None:
                parent_leases = getattr(getattr(parent, "experiments", None), "active_leases", None)
                if isinstance(parent_leases, Mapping):
                    active_leases_count = len(parent_leases)
            watchdog_own_cost = (
                float(workflow.cached_usage_summary.total.cost_usd)
                if parent is not None and workflow.cached_usage_summary is not None
                else 0.0
            )
            reasons.extend(
                _evaluate_queue_circuit_breakers(
                    ckpt=ckpt,
                    q_metrics=q_metrics,
                    pulses=pulses,
                    state_rows=state_rows,
                    pacing=pacing,
                    baseline_settled=baseline_settled_now,
                    active_leases_count=active_leases_count,
                    watchdog_own_cost_usd=watchdog_own_cost,
                    cost_budget_usd=cost_budget_usd,
                )
            )
            disk_severity = str(q_metrics.get("disk_waterline") or "ok")
            raw_free_gib = q_metrics.get("disk_free_gib")
            free_gib = (
                float(raw_free_gib)
                if isinstance(raw_free_gib, int | float) and not isinstance(raw_free_gib, bool)
                else -1.0
            )
            if disk_severity == "ok":
                ckpt.seen_low_disk_free_gib_watermark = None
            elif free_gib >= 0.0 and (
                ckpt.seen_low_disk_free_gib_watermark is None
                or free_gib <= ckpt.seen_low_disk_free_gib_watermark - 1.0
                or (
                    disk_severity == "critical"
                    and ckpt.seen_low_disk_free_gib_watermark >= DEFAULT_CRITICAL_DISK_FREE_GIB
                )
            ):
                reclaimed_ids: list[str] = []
                if parent is not None and hasattr(parent, "exploration_pool"):
                    reclaimed_ids = await asyncio.to_thread(
                        reclaim_retired_workspaces,
                        parent.exploration_pool,
                        parent.workspaces_directory,
                        protected_parent_ids=parent.live_protected_workspace_ids(),
                        shared_cache=parent.shared_cache,
                    )
                    refreshed_disk = await asyncio.to_thread(
                        inspect_workspace_disk_waterline,
                        target_dir,
                    )
                    if refreshed_disk is not None:
                        disk_severity = refreshed_disk.severity
                        free_gib = refreshed_disk.free_gib
                        poll_cache.disk_status = (free_gib, disk_severity)
                        poll_cache.last_disk_mono = time.monotonic()
                        if poll_cache.q_metrics is not None:
                            poll_cache.q_metrics["disk_waterline"] = disk_severity
                            poll_cache.q_metrics["disk_free_gib"] = free_gib
                if disk_severity in ("low", "critical"):
                    ckpt.seen_low_disk_free_gib_watermark = free_gib
                    reasons.append(
                        f"low_host_disk_space(free_gib={free_gib:.2f},severity={disk_severity},"
                        f"reclaimed={len(reclaimed_ids)})"
                    )
                else:
                    ckpt.seen_low_disk_free_gib_watermark = None

        # Stage: Cold-start foundation milestones coalesced into `#0` settlement.
        if not ckpt.seen_target_profile_ready and snap.target_profile_ready:
            ckpt.seen_target_profile_ready = True
            if "cold_start_target_profile_ready" not in ckpt.deferred_wake_reasons:
                ckpt.deferred_wake_reasons.append("cold_start_target_profile_ready")
        if not ckpt.seen_experiment_runbook_ready and snap.experiment_runbook_ready:
            ckpt.seen_experiment_runbook_ready = True
            if "cold_start_experiment_runbook_ready" not in ckpt.deferred_wake_reasons:
                ckpt.deferred_wake_reasons.append("cold_start_experiment_runbook_ready")

        if not ckpt.seen_baseline_settled and baseline_settled_now:
            ckpt.seen_baseline_settled = True
            if cold_start_baseline:
                reasons.append("baseline_settled")

        # Stage: Target pool settlements and anomaly streaks.
        newly_settled_candidates: list[ExplorationItem] = []
        if items:
            target_slots = read_active_explorer_slot_count(target_dir)
            hardware_settled_candidates = [
                it
                for _, it in sorted(
                    enumerate(items),
                    key=lambda entry: item_settlement_order_key(entry[0], entry[1]),
                )
                if it.exploration_id
                and it.exploration_id != BASELINE_ID
                and it.status in ("mature", "retired", "rejected")
                and (inner_dir is not None or not is_unprobed_draft_retirement(it))
            ]
            newly_settled_candidates = ckpt.unseen_settled_candidates(hardware_settled_candidates)
            settled_delta = len(newly_settled_candidates)
            base_batch = (
                max(policy.settle_batch_size, 2)
                if ckpt.horizon_mode != "tight"
                and ((target_slots >= 3 and ckpt.initial_checkin_done) or target_slots >= 6)
                else max(1, policy.settle_batch_size)
            )
            effective_batch = (
                min(6, max(base_batch, round(base_batch * pacing.overhead_dilation)))
                if pacing is not None
                and ckpt.horizon_mode != "tight"
                and pacing.overhead_dilation > 1.15
                else base_batch
            )
            if settled_delta >= effective_batch and (
                not in_quiet_window or ckpt.horizon_mode == "tight"
            ):
                ckpt.record_seen_settled_candidates(newly_settled_candidates)
                settled_tags = ",".join(
                    f"#{it.exploration_id}:{it.status}"
                    for it in newly_settled_candidates
                    if it.exploration_id
                )
                reasons.append(f"candidate_nodes_settled({settled_tags})")
                newly_settled_candidates = []

        allow_routine_streaks = not in_quiet_window or ckpt.horizon_mode == "tight"
        if snap.pool_read_ok:
            streak_key = (
                snap.pool_token,
                snap.blocker,
                allow_routine_streaks,
                stall_threshold,
                inner_dir is None,
                snap.landmarks_sig,
                snap.ckpt_sig,
                snap.task_dir_sig,
                snap.states_sig,
            )
            if snap.pool_write_race or streak_key != poll_cache.last_streak_key:
                target_streaks = (
                    await asyncio.to_thread(compute_pool_anomaly_streaks, target_dir, items)
                    if items and allow_routine_streaks
                    else None
                )
                if not snap.pool_write_race:
                    poll_cache.last_streak_key = streak_key
                reasons.extend(
                    ckpt.evaluate_pool_anomaly_streaks(
                        target_dir,
                        items,
                        blocker=snap.blocker,
                        stall_step=stall_threshold,
                        base_stall_floor=stall_threshold,
                        check_closed_door=(inner_dir is None),
                        allow_routine_streaks=allow_routine_streaks,
                        inner=False,
                        precomputed_streaks=target_streaks,
                    )
                )

        # Stage: Layer-2 (`rsi-default`) managed inner session supervision.
        inner_has_own_watchdog = False
        if inner_dir is not None:
            resolved_inner = inner_dir.resolve()
            inner_snap = await asyncio.to_thread(
                _poll_inner_snapshot,
                inner_dir,
                resolved_inner,
                explicit_wake=has_explicit_wake,
            )
            if inner_snap.pool_read_ok:
                inner_state = poll_cache.inner_states.get(resolved_inner)
                if inner_state is None:
                    inner_state = _InnerPollState()
                    poll_cache.inner_states[resolved_inner] = inner_state
                inner_state.items = inner_snap.items
                inner_state.blocker = inner_snap.blocker
                if not inner_snap.pool_write_race:
                    inner_state.pool_token = inner_snap.pool_token
                    inner_state.states_sig = inner_snap.states_sig
                if inner_snap.usage_refreshed and inner_snap.usage is not None:
                    inner_state.usage = inner_snap.usage
                    inner_state.usage_mono = inner_snap.poll_mono
            inner_has_own_watchdog = inner_snap.wd_state == WorkflowState.RUNNING.value
            if (
                inner_snap.live
                and inner_snap.wd_state
                not in ("", WorkflowState.RUNNING.value, WorkflowState.COMPLETED.value)
                and ckpt.seen_inner_watchdog_stopped_state != inner_snap.wd_state
            ):
                ckpt.seen_inner_watchdog_stopped_state = inner_snap.wd_state
                reasons.append(
                    f"inner_session({inner_dir.name}): inner_watchdog_{inner_snap.wd_state}"
                )
            elif inner_has_own_watchdog:
                ckpt.seen_inner_watchdog_stopped_state = ""

            if not inner_has_own_watchdog:
                if not inner_snap.det_fault_reason:
                    ckpt.seen_inner_deterministic_fault_reason = ""
                elif inner_snap.det_fault_reason != ckpt.seen_inner_deterministic_fault_reason:
                    ckpt.seen_inner_deterministic_fault_reason = inner_snap.det_fault_reason
                    safe_inner_df = (
                        inner_snap.det_fault_reason[:180].replace("(", "[").replace(")", "]")
                    )
                    reasons.append(
                        f"inner_session({inner_dir.name}): deterministic_eval_fault(reason={safe_inner_df})"
                    )
                inner_key = str(resolved_inner)
                if inner_key not in seeded_inner_keys:
                    pulse_monitor.seed_baseline(inner_key, inner_snap.pulses)
                    seeded_inner_keys.add(inner_key)
                else:
                    inner_suppressed = ckpt.resolve_suppressed_routine_members(
                        inner_snap.pulses,
                        in_quiet_window=in_quiet_window,
                    )
                    reasons.extend(
                        f"inner_session({inner_dir.name}): {sig}"
                        for sig in pulse_monitor.evaluate_wakeup_signals(
                            inner_key,
                            inner_snap.pulses,
                            criteria=effective_criteria,
                            suppress_routine_members=inner_suppressed,
                            idle_eval_units=inner_snap.idle_units,
                        )
                    )

            if inner_snap.pool_read_ok and (
                inner_snap.pool_token is not None or inner_snap.pool_write_race
            ):
                inner_streak_key = (
                    resolved_inner,
                    inner_snap.pool_token,
                    inner_snap.blocker,
                    allow_routine_streaks,
                    stall_threshold,
                    inner_has_own_watchdog,
                    inner_snap.landmarks_sig,
                    inner_snap.ckpt_sig,
                    inner_snap.task_dir_sig,
                    inner_snap.states_sig,
                )
                if (
                    inner_snap.pool_write_race
                    or inner_streak_key != poll_cache.last_inner_streak_key
                ):
                    inner_zero_hw_mult = 2 if inner_has_own_watchdog else 1
                    inner_streaks = (
                        await asyncio.to_thread(
                            compute_pool_anomaly_streaks,
                            inner_dir,
                            inner_snap.items,
                            zero_hw_multiplier=inner_zero_hw_mult,
                        )
                        if inner_snap.items and allow_routine_streaks
                        else None
                    )
                    if not inner_snap.pool_write_race:
                        poll_cache.last_inner_streak_key = inner_streak_key
                    reasons.extend(
                        ckpt.evaluate_pool_anomaly_streaks(
                            inner_dir,
                            inner_snap.items,
                            blocker=inner_snap.blocker,
                            stall_step=stall_threshold * 2
                            if inner_has_own_watchdog
                            else stall_threshold,
                            base_stall_floor=stall_threshold,
                            zero_hw_multiplier=inner_zero_hw_mult,
                            allow_routine_streaks=allow_routine_streaks,
                            inner=True,
                            precomputed_streaks=inner_streaks,
                        )
                    )

        # Stage: Dynamic adaptive check-in horizon.
        if (
            inner_has_own_watchdog
            and parent is None
            and (target_snap := await workflow.target_monitor.snapshot_async(str(target_dir)))
            is not None
        ):
            turn_delta = target_snap.settled_worker_turns - ckpt.seen_target_settled_turns
            at_cycle_boundary = (
                target_snap.live_running_worker_agents == 0
                or (
                    bool(target_reset_origins)
                    and bool(target_snap.active_worker_steps)
                    and set(target_snap.active_worker_steps) <= target_reset_origins
                )
                or (not target_reset_origins and turn_delta >= stall_threshold)
            )
            if turn_delta > 0 and at_cycle_boundary:
                ckpt.seen_target_settled_turns = target_snap.settled_worker_turns
                reasons.append(f"outer_session_turn_settled(turns=+{turn_delta})")
            elif reasons:
                ckpt.seen_target_settled_turns = max(
                    ckpt.seen_target_settled_turns, target_snap.settled_worker_turns
                )

        has_active_pool_items = any(
            it.status in ("exploring", "queued_for_experiment", "experimenting") for it in items
        )
        has_live_non_coord_pulses = any(
            p.state in ("running", "queued")
            and (p.role or "").lower() != "coordinator"
            and not p.member.endswith("/coordinator")
            for p in pulses
        )
        outer_bootstrap_in_flight = bool(
            getattr(parent, "inner_bootstrap_in_progress", False)
            or (
                snap.pool_read_ok
                and not cold_start_baseline
                and inner_dir is None
                and not has_active_pool_items
                and not has_live_non_coord_pulses
            )
        )
        outer_dormant_with_guarded_inner = bool(
            outer_bootstrap_in_flight
            or (
                snap.pool_read_ok
                and inner_dir is not None
                and inner_has_own_watchdog
                and not has_active_pool_items
                and not has_live_non_coord_pulses
            )
        )
        if outer_dormant_with_guarded_inner:
            ckpt.next_check_at_epoch = None
        elif ckpt.next_check_at_epoch is None:
            derived_horizon = cap_watchdog_checkin_horizon(
                workflow,
                target_dir,
                derive_watchdog_checkin_horizon_seconds(
                    workflow,
                    target_dir,
                    inner_dir=inner_dir if inner_has_own_watchdog else None,
                    pacing=pacing,
                ),
                pulses=pulses,
                has_active_items=has_active_pool_items,
                inner_dir=inner_dir,
                pacing=pacing,
                pre_baseline_cold_start=pre_baseline_cold_start,
            )
            if derived_horizon is not None and derived_horizon > 0:
                ckpt.next_check_after_seconds = derived_horizon
                ckpt.next_check_at_epoch = now_wall + float(derived_horizon)
        else:
            horizon_cap = _resolve_watchdog_horizon_cap_seconds(
                workflow,
                target_dir,
                pacing=pacing,
                inner_dir=inner_dir,
                pre_baseline_cold_start=pre_baseline_cold_start,
            )
            max_due = now_wall + float(horizon_cap)
            if ckpt.next_check_at_epoch > max_due and _has_live_workers_or_experiments(
                workflow,
                target_dir,
                pulses=pulses,
                has_active_items=has_active_pool_items,
                inner_dir=inner_dir,
            ):
                ckpt.next_check_after_seconds = horizon_cap
                ckpt.next_check_at_epoch = max_due
        if (
            not outer_dormant_with_guarded_inner
            and ckpt.next_check_at_epoch is not None
            and now_wall >= ckpt.next_check_at_epoch
            and (not in_quiet_window or ckpt.horizon_mode == "tight")
        ):
            ckpt.next_check_at_epoch = None
            reasons.append("scheduled_adaptive_checkin")

        if reasons:
            if urgent_explicit:
                ckpt.pending_urgent_wake_reasons = sorted(urgent_explicit & set(reasons))
            if newly_settled_candidates:
                ckpt.record_seen_settled_candidates(newly_settled_candidates)
                if settled_tags := ",".join(
                    f"#{it.exploration_id}:{it.status}"
                    for it in newly_settled_candidates
                    if it.exploration_id
                ):
                    reasons.append(f"candidate_nodes_settled({settled_tags})")
            if ckpt.deferred_wake_reasons:
                reasons.extend(ckpt.deferred_wake_reasons)
                ckpt.deferred_wake_reasons.clear()
            return list(dict.fromkeys(reasons)), pulses

        if parent is None:
            rec = await asyncio.to_thread(read_workflow_session, target_dir)
            if not isinstance(rec, dict) or rec.get("state") != WorkflowState.RUNNING.value:
                return ["standalone_reference_inspection"], pulses

        wait_events = [
            workflow.attached_close_event.wait(),
            workflow.stop_requested.wait(),
            workflow.operator_interrupt.wait(),
        ]
        if parent is not None:
            wait_events.append(parent.agent_scheduler.quota_changed.wait())
            if isinstance(parent_wake := getattr(parent, "watchdog_wake", None), asyncio.Event):
                wait_events.append(parent_wake.wait())
        try:
            await asyncio.wait_for(
                workflow.wait_for_first_signal(*wait_events),
                timeout=ANOMALY_POLL_SECONDS,
            )
            workflow.operator_interrupt.clear()
            woke_by_signal = True
        except TimeoutError:
            pass
    return [], ()


def _read_explicit_watchdog_interval_override(
    payload: Mapping[str, object] | None,
) -> int | None:
    """Return user-pinned `agent_team.watchdog_interval_seconds` when explicitly set != default."""
    if not isinstance(payload, Mapping):
        return None
    sub = payload.get("task_submission", payload)
    team = sub.get("agent_team") if isinstance(sub, Mapping) else None
    if not isinstance(team, Mapping) or "watchdog_interval_seconds" not in team:
        return None
    raw_val = team.get("watchdog_interval_seconds")
    if (
        isinstance(raw_val, int | float)
        and not isinstance(raw_val, bool)
        and math.isfinite(float(raw_val))
        and float(raw_val) > 0.0
    ):
        pinned = max(1, round(float(raw_val)))
        if pinned != MAX_WATCHDOG_CHECKIN_SECONDS:
            return pinned
    return None


def _resolve_watchdog_horizon_cap_seconds(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    pacing: ProportionalPacingSnapshot | None = None,
    inner_dir: Path | None = None,
    pre_baseline_cold_start: bool = False,
) -> int:
    """Resolve the physical upper-bound Watchdog check-in interval preserving `overhead_dilation`."""
    payload: Mapping[str, object] | None = None
    parent = workflow.attached_parent
    parent_rev = parent.task.current_task if parent is not None else None
    if parent_rev is not None:
        payload = parent_rev.task_submission.model_dump(mode="json")
    elif workflow.task.current_task is not None:
        payload = workflow.task.current_task.task_submission.model_dump(mode="json")
    if payload is None:
        payload = read_latest_task_revision(target_dir)

    eff_pacing = pacing or resolve_session_proportional_pacing(
        target_dir,
        companion_session_directory=inner_dir,
        configured_watchdog_default=MAX_WATCHDOG_CHECKIN_SECONDS,
    )
    explicit_override = _read_explicit_watchdog_interval_override(payload)
    if explicit_override is not None:
        resolved = resolve_effective_watchdog_interval_seconds(
            payload,
            session_directory=target_dir,
            default=MAX_WATCHDOG_CHECKIN_SECONDS,
        )
        if resolved is None or resolved <= 0:
            cap = MAX_WATCHDOG_CHECKIN_SECONDS
        else:
            base_cap = min(MAX_WATCHDOG_CHECKIN_SECONDS, max(60, int(resolved)))
            if eff_pacing.overhead_dilation > 1.0:
                dilated = round(base_cap * eff_pacing.overhead_dilation)
                dilation_ceiling = max(base_cap, eff_pacing.watchdog_fallback_seconds)
                if eff_pacing.time_budget_seconds is not None:
                    dilation_ceiling = max(
                        dilation_ceiling,
                        min(
                            MAX_WATCHDOG_CHECKIN_SECONDS,
                            round(eff_pacing.time_budget_seconds * 0.75),
                        ),
                    )
                cap = min(MAX_WATCHDOG_CHECKIN_SECONDS, min(dilation_ceiling, dilated))
            else:
                cap = base_cap
        if pre_baseline_cold_start:
            cap = max(cap, eff_pacing.cold_start_stall_seconds)
        return max(60, int(cap))

    cap = eff_pacing.watchdog_fallback_seconds
    if pre_baseline_cold_start:
        cap = max(cap, eff_pacing.cold_start_stall_seconds)
    return max(60, int(cap))


def _pacing_from_telemetry_metrics(
    q_metrics: Mapping[str, int | float | str] | None,
) -> ProportionalPacingSnapshot | None:
    """Derive `ProportionalPacingSnapshot` in O(1) from `collect_watchdog_poll_metrics` or `collect_session_telemetry_metrics`."""
    if q_metrics is None:
        return None
    raw_tb = float(q_metrics.get("time_budget_seconds") or 0.0)
    raw_eval_p50 = float(q_metrics.get("eval_duration_p50_sec") or 0.0)
    raw_node_p50 = float(q_metrics.get("node_duration_p50_sec") or 0.0)
    raw_full_node_p50 = float(q_metrics.get("full_eval_node_duration_p50_sec") or 0.0)
    effective_node_p50 = raw_full_node_p50 if raw_full_node_p50 > 0.0 else raw_node_p50
    return compute_proportional_pacing(
        time_budget_seconds=(raw_tb if raw_tb > 0.0 else None),
        elapsed_seconds=float(q_metrics.get("elapsed_seconds") or 0.0),
        total_tokens=int(q_metrics.get("combined_tokens") or q_metrics.get("total_tokens") or 0),
        worker_share=float(q_metrics.get("worker_share_pct") or 0.0) / 100.0,
        oversight_share=float(q_metrics.get("oversight_share_pct") or 0.0) / 100.0,
        knowledge_share=float(q_metrics.get("knowledge_share_pct") or 0.0) / 100.0,
        is_coupled_rsi=bool(int(q_metrics.get("is_coupled_rsi") or 0)),
        eval_duration_p50_seconds=(raw_eval_p50 if raw_eval_p50 > 0.0 else None),
        node_duration_p50_seconds=(effective_node_p50 if effective_node_p50 > 0.0 else None),
        configured_watchdog_default=MAX_WATCHDOG_CHECKIN_SECONDS,
    )


def derive_watchdog_checkin_horizon_seconds(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    inner_dir: Path | None = None,
    fallback_elapsed_seconds: float = 0.0,
    pacing: ProportionalPacingSnapshot | None = None,
) -> int | None:
    """Derive a bounded fallback check-in interval respecting physical task timescale and overhead share."""
    ckpt = workflow.checkpoint
    eff_pacing = pacing or resolve_session_proportional_pacing(
        target_dir,
        active_seconds=fallback_elapsed_seconds or None,
        companion_session_directory=inner_dir,
        configured_watchdog_default=MAX_WATCHDOG_CHECKIN_SECONDS,
    )
    pre_baseline = not ckpt.initial_checkin_done and not ckpt.seen_baseline_settled
    effective_cap = _resolve_watchdog_horizon_cap_seconds(
        workflow,
        target_dir,
        pacing=eff_pacing,
        inner_dir=inner_dir,
        pre_baseline_cold_start=pre_baseline,
    )
    if pre_baseline:
        return effective_cap

    dilation = 1.0 if ckpt.horizon_mode == "tight" else eff_pacing.overhead_dilation
    mode = ckpt.horizon_mode
    base_mode_floor = 60 if mode == "tight" else (600 if mode == "relaxed" else 300)
    mode_floor = min(base_mode_floor, max(30, effective_cap // 2))
    raw_quiet = int(ckpt.wake_policy.min_quiet_seconds)
    effective_quiet = (
        min(raw_quiet, max(45, effective_cap // 2))
        if effective_cap < 300
        else min(raw_quiet, effective_cap)
    )
    quiet_floor = max(mode_floor, round(effective_quiet * dilation))

    live_estimates: list[int] = []
    if workflow.attached_parent is not None:
        active_leases = getattr(
            getattr(workflow.attached_parent, "experiments", None), "active_leases", None
        )
        if isinstance(active_leases, Mapping):
            for lease in active_leases.values():
                est = getattr(lease, "estimated_seconds", None)
                chk = getattr(lease, "check_after_seconds", None)
                if isinstance(est, int | float) and not isinstance(est, bool) and int(est) > 0:
                    live_estimates.append(int(est))
                elif isinstance(chk, int | float) and not isinstance(chk, bool) and int(chk) > 0:
                    live_estimates.append(round(float(chk)))
    snap = workflow.target_monitor.snapshot(str(target_dir))
    if inner_dir is not None:
        inner_base = derive_session_checkin_horizon_seconds(
            workflow.target_monitor.snapshot(str(inner_dir)),
            fallback_elapsed_seconds=fallback_elapsed_seconds,
        )
        if inner_base is not None and inner_base > 0:
            return min(effective_cap, max(round(inner_base * 2 * dilation), quiet_floor))
        outer_base = derive_session_checkin_horizon_seconds(
            snap,
            active_estimated_seconds=live_estimates,
            fallback_elapsed_seconds=fallback_elapsed_seconds,
        )
        return (
            min(effective_cap, max(round(outer_base * 2 * dilation), quiet_floor))
            if outer_base is not None
            else None
        )
    raw_derived = derive_session_checkin_horizon_seconds(
        snap,
        active_estimated_seconds=live_estimates,
        fallback_elapsed_seconds=fallback_elapsed_seconds,
    )
    return (
        min(effective_cap, max(round(float(raw_derived) * dilation), quiet_floor))
        if raw_derived is not None and raw_derived > 0
        else None
    )


def cap_watchdog_checkin_horizon(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    raw_seconds: int | None,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    has_active_items: bool | None = None,
    inner_dir: Path | None = None,
    pacing: ProportionalPacingSnapshot | None = None,
    pre_baseline_cold_start: bool = False,
) -> int | None:
    """Enforce the calibrated task Watchdog horizon cap whenever live workers or experiments run."""
    if raw_seconds is None or raw_seconds <= 0:
        return None
    capped = int(raw_seconds)
    horizon_cap = _resolve_watchdog_horizon_cap_seconds(
        workflow,
        target_dir,
        pacing=pacing,
        inner_dir=inner_dir,
        pre_baseline_cold_start=pre_baseline_cold_start,
    )
    if capped > horizon_cap and _has_live_workers_or_experiments(
        workflow,
        target_dir,
        pulses=pulses,
        has_active_items=has_active_items,
        inner_dir=inner_dir,
    ):
        return horizon_cap
    return capped


def resolve_target_reset_origin_steps(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path | None,
) -> frozenset[str]:
    """Return cached declared `StateGraph.reset_origins` step names for `target_dir`."""
    if target_dir is None or not target_dir.is_dir():
        return frozenset()
    resolved_target = target_dir.resolve()
    cached = workflow.cached_target_reset_origins
    if cached is not None and cached[0] == resolved_target:
        return cached[1]
    target_definition = resolve_target_workflow_definition(workflow, resolved_target)
    origins: frozenset[str] = frozenset()
    if target_definition is not None:
        target_cls = (
            target_definition if isinstance(target_definition, type) else type(target_definition)
        )
        if issubclass(target_cls, BaseWorkflow):
            module_file = inspect.getsourcefile(target_cls)
            pkg_dir = Path(module_file).resolve().parent if module_file else None
            origins = frozenset(
                str(origin)
                for graph in discover_workflow_state_graphs(target_cls, pkg_dir)
                for origin in graph.reset_origins
            )
    workflow.cached_target_reset_origins = (resolved_target, origins)
    return origins


def resolve_edit_exempt_target_roles(
    workflow: SidecarWatchdogWorkflow,
    *,
    target_dir: Path,
    inner_dir: Path | None,
) -> frozenset[str]:
    """Resolve workflow-draft authoring roles exempt from fast-worker unprobed-edit thresholds."""
    target_definition = resolve_target_workflow_definition(workflow, target_dir)
    if target_definition is None:
        return frozenset()
    if isinstance(
        explicit := getattr(target_definition, "watchdog_edit_exempt_role_names", None),
        frozenset | set,
    ):
        return frozenset(str(role) for role in explicit)
    target_cls = (
        target_definition if isinstance(target_definition, type) else type(target_definition)
    )
    is_meta_supervisor = (
        inner_dir is not None
        or hasattr(target_definition, "inner_monitor")
        or callable(getattr(target_definition, "combined_spend_telemetry", None))
    )
    if is_meta_supervisor and issubclass(target_cls, LeadCheckerPoolWorkflow):
        lead_role_name = getattr(getattr(target_cls, "lead_role_cls", None), "role_name", None)
        if isinstance(lead_role_name, str) and lead_role_name.strip():
            return frozenset({lead_role_name.strip()})
    return frozenset()


def _is_cold_start_baseline(parent: object, target_dir: Path) -> bool:
    """Return whether `#0` was cold-start authored/evaluated rather than pre-seeded from a known workflow."""
    parent_ckpt = getattr(parent, "checkpoint", None)
    if isinstance(raw_attr := getattr(parent_ckpt, "cold_start_baseline", None), bool):
        return raw_attr
    ckpt_file = (
        target_dir
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )
    if ckpt_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping) and isinstance(
                disk_val := payload.get("cold_start_baseline"), bool
            ):
                return disk_val
    return True


def compute_idle_empty_hardware_grace_seconds(
    q_metrics: Mapping[str, int | float | str],
    pacing: ProportionalPacingSnapshot | None = None,
) -> tuple[int, bool]:
    """Return `(grace_s, has_time_to_act)` for idle-empty-queue hardware alerts anchored on `eval_duration_p50_sec`."""
    raw_eval_p50 = float(q_metrics.get("eval_duration_p50_sec") or 0.0)
    exogenous_eval_s = raw_eval_p50 if raw_eval_p50 > 0.0 else 180.0
    exogenous_grace = max(180.0, min(600.0, exogenous_eval_s * 1.5))
    h_scale = pacing.horizon_scale if pacing is not None else 1.0
    rem_time = pacing.remaining_time_seconds if pacing is not None else None
    tb = pacing.time_budget_seconds if pacing is not None else None
    min_actionable_rem = max(45.0, min(120.0, exogenous_eval_s * 0.45))
    has_time_to_act = rem_time is None or rem_time >= min_actionable_rem
    if tb is not None and rem_time is not None:
        horizon_grace = tb * (0.10 + 0.04 * h_scale)
        grace_s = max(
            90,
            round(min(exogenous_grace, max(90.0, horizon_grace), rem_time * 0.50)),
        )
    else:
        grace_s = max(180, round(exogenous_grace))
    return grace_s, has_time_to_act


def _evaluate_queue_circuit_breakers(
    *,
    ckpt: object,
    q_metrics: Mapping[str, int | float | str],
    pulses: Sequence[MemberInFlightPulse],
    state_rows: Sequence[Mapping[str, object]],
    pacing: ProportionalPacingSnapshot | None = None,
    baseline_settled: bool = False,
    active_leases_count: int = 0,
    watchdog_own_cost_usd: float = 0.0,
    cost_budget_usd: float | None = None,
) -> list[str]:
    """Check Priority-0 idle-hardware-with-queue, sustained idle-empty-queue, and queue-backlog circuit breakers."""
    from .checkpoint import SidecarWatchdogCheckpoint

    assert isinstance(ckpt, SidecarWatchdogCheckpoint)
    reasons: list[str] = []
    non_def_q = int(q_metrics.get("non_deferred_queued_nodes") or 0)
    tier1_q = int(q_metrics.get("tier1_screen_verified_full_queued_nodes") or 0)
    free_u = int(q_metrics.get("free_experiment_units") or 0)
    exp_running_nodes = int(q_metrics.get("experimenting_nodes") or 0)
    idle_gap_s = int(q_metrics.get("idle_units_with_queue_seconds") or 0)
    stalled_q_s = int(q_metrics.get("stalled_queue_seconds") or 0)
    interrupted_leases = int(q_metrics.get("interrupted_leases") or 0)
    det_fault = str(q_metrics.get("deterministic_fault_reason") or "").strip()
    idle_empty_q_s = int(q_metrics.get("idle_hardware_empty_queue_seconds") or 0)
    oldest_q_s = int(q_metrics.get("oldest_queued_wait_seconds") or 0)
    if not det_fault:
        ckpt.seen_deterministic_fault_reason = ""
    elif det_fault != ckpt.seen_deterministic_fault_reason:
        ckpt.seen_deterministic_fault_reason = det_fault
        ckpt.unsnooze_role_members(pulses, "Experimenter")
        safe_det = det_fault[:180].replace("(", "[").replace(")", "]")
        reasons.append(f"deterministic_eval_fault(reason={safe_det})")

    exp_launching = any(
        (p.role or "") == "Experimenter"
        and p.state == "running"
        and (p.step or "").strip().lower()
        in (
            "run_experiment",
            "check_experiments",
            "study_environment",
            "deterministic_fault_repair",
        )
        and not p.idle_leased_units
        for p in pulses
    )
    idle_queue_alert_fired = False
    if non_def_q > 0 and free_u > 0:
        if (
            idle_gap_s >= _IDLE_QUEUE_LAUNCH_GRACE_SECONDS
            and (not exp_launching or idle_gap_s >= _IDLE_QUEUE_LAUNCH_GRACE_SECONDS * 3)
            and (
                ckpt.seen_idle_queue_gap_watermark == 0
                or idle_gap_s >= ckpt.seen_idle_queue_gap_watermark + 180
            )
        ):
            ckpt.seen_idle_queue_gap_watermark = idle_gap_s
            ckpt.unsnooze_role_members(pulses, "Experimenter")
            idle_queue_alert_fired = True
            reasons.append(
                f"idle_units_with_queued_experiments("
                f"queued={non_def_q},free_units={free_u},idle_seconds={idle_gap_s})"
            )
    else:
        ckpt.seen_idle_queue_gap_watermark = 0

    if non_def_q > 0 and exp_running_nodes == 0:
        if idle_queue_alert_fired:
            ckpt.seen_stalled_queue_watermark = max(ckpt.seen_stalled_queue_watermark, stalled_q_s)
        elif (
            stalled_q_s >= _IDLE_QUEUE_LAUNCH_GRACE_SECONDS
            and (not exp_launching or stalled_q_s >= _IDLE_QUEUE_LAUNCH_GRACE_SECONDS * 3)
            and (
                ckpt.seen_stalled_queue_watermark == 0
                or stalled_q_s >= ckpt.seen_stalled_queue_watermark + 180
            )
        ):
            ckpt.seen_stalled_queue_watermark = max(1, stalled_q_s)
            ckpt.unsnooze_role_members(pulses, "Experimenter")
            reasons.append(
                f"stalled_experiment_queue_zero_execution("
                f"queued={non_def_q},running=0,free_units={free_u},"
                f"interrupted_leases={interrupted_leases},stalled_seconds={stalled_q_s})"
            )
    else:
        ckpt.seen_stalled_queue_watermark = 0

    exp_seats = max(
        1,
        sum(
            1
            for r in state_rows
            if r.get("role") == "Experimenter"
            and str(r.get("state") or "").lower() not in ("retired", "failed")
        ),
    )
    backlog_threshold = max(4, exp_seats * 3)
    if (non_def_q >= backlog_threshold and oldest_q_s >= 180) or (
        tier1_q > 0 and oldest_q_s >= 300
    ):
        if (
            ckpt.seen_queue_backlog_watermark == 0
            or non_def_q >= ckpt.seen_queue_backlog_watermark + 2
        ):
            ckpt.seen_queue_backlog_watermark = max(non_def_q, backlog_threshold)
            ckpt.unsnooze_role_members(pulses, "Experimenter")
            reasons.append(
                f"experiment_queue_backlog_pressure("
                f"queued={non_def_q},tier1_full={tier1_q},oldest_wait_s={oldest_q_s})"
            )
    elif non_def_q <= 1:
        ckpt.seen_queue_backlog_watermark = 0

    uses_eval = bool(int(q_metrics.get("uses_eval_pool") or 0))
    if uses_eval:
        elapsed_s = int(q_metrics.get("elapsed_seconds") or 0)
        formal_evals = int(q_metrics.get("formal_evaluations") or 0)
        tot_cost = float(q_metrics.get("total_cost_usd") or 0.0)
        is_coupled_rsi = bool(int(q_metrics.get("is_coupled_rsi") or 0))
        oversight_cost = (
            float(q_metrics.get("oversight_cost_usd") or 0.0) if not is_coupled_rsi else 0.0
        )
        excluded_self_cost = max(0.0, float(watchdog_own_cost_usd), oversight_cost)
        non_watchdog_cost = max(0.0, tot_cost - excluded_self_cost)
        off_pct = float(q_metrics.get("off_node_spend_share_pct") or 0.0)
        hw_idle_pct = float(q_metrics.get("eval_hardware_idle_pct") or 0.0)
        total_u = int(q_metrics.get("experiment_resource_units") or 0)
        eff_active_leases = max(
            0,
            int(active_leases_count),
            int(q_metrics.get("experimenting_nodes") or 0),
        )
        dilation = max(1.0, pacing.overhead_dilation) if pacing is not None else 1.0
        stall_window_s = max(180, pacing.cold_start_stall_seconds) if pacing is not None else 900
        if cost_budget_usd is not None and cost_budget_usd > 0.0:
            raw_step = min(cost_budget_usd * 0.15, math.sqrt(cost_budget_usd) * 1.2)
            spend_step: float | None = min(
                cost_budget_usd * 0.50,
                max(0.01, raw_step * dilation),
            )
        else:
            spend_step = None
        if formal_evals == 0 and eff_active_leases == 0:
            dilated_stall_s = max(180, round(stall_window_s * dilation))
            time_bucket = elapsed_s // dilated_stall_s
            spend_bucket = int(non_watchdog_cost // spend_step) if spend_step is not None else 0
            zero_bucket = max(spend_bucket, time_bucket)
            if zero_bucket >= 1 and zero_bucket > ckpt.seen_zero_eval_burn_watermark:
                ckpt.seen_zero_eval_burn_watermark = zero_bucket
                reasons.append(
                    f"zero_eval_burn_imbalance(formal_evals=0,cost=${non_watchdog_cost:.2f},elapsed={elapsed_s}s)"
                )
        elif formal_evals > 0:
            ckpt.seen_zero_eval_burn_watermark = 0

        imb_window_s = max(300, round(stall_window_s * dilation))
        imb_spend_bucket = int(non_watchdog_cost // spend_step) if spend_step is not None else 0
        imb_bucket = imb_spend_bucket + (elapsed_s // imb_window_s)
        has_nonzero_imbalance_spend = (
            non_watchdog_cost >= spend_step if spend_step is not None else non_watchdog_cost > 0.0
        )
        if (
            eff_active_leases == 0
            and elapsed_s >= imb_window_s
            and has_nonzero_imbalance_spend
            and off_pct >= 75.0
            and (total_u == 0 or hw_idle_pct > 90.0)
            and imb_bucket > ckpt.seen_off_node_imbalance_watermark
        ):
            ckpt.seen_off_node_imbalance_watermark = imb_bucket
            reasons.append(
                f"off_node_idle_hardware_imbalance(off_node={off_pct:.0f}%,"
                f"hw_idle={hw_idle_pct:.0f}%,cost=${non_watchdog_cost:.2f})"
            )

        active_explorers = [
            p
            for p in pulses
            if (p.role or "") == "Explorer"
            and p.state == "running"
            and (p.step or "").strip().lower() in ("implement_and_probe", "select_direction")
        ]
        hardware_all_idle_empty_queue = (
            baseline_settled and total_u > 0 and free_u >= total_u and non_def_q == 0
        )
        if not hardware_all_idle_empty_queue:
            ckpt.seen_idle_empty_hw_watermark = 0
        elif active_explorers:
            # Anchor hardware-idle grace strictly on exogenous `eval_duration_p50_sec` (never
            # endogenous `node_duration_p50` or `overhead_dilation`) and never reset on unrelated
            # check-ins or transient step-transition gaps while hardware stays completely idle.
            grace_s, has_time_to_act = compute_idle_empty_hardware_grace_seconds(
                q_metrics,
                pacing,
            )
            rem_time = pacing.remaining_time_seconds if pacing is not None else None
            raw_own_elapsed = q_metrics.get("own_elapsed_seconds")
            own_elapsed_s = (
                int(raw_own_elapsed)
                if isinstance(raw_own_elapsed, int | float)
                and not isinstance(raw_own_elapsed, bool)
                and int(raw_own_elapsed) >= 0
                else elapsed_s
            )
            max_step_age = max(
                (
                    max(0, round(own_elapsed_s - float(p.turn_started_at_seconds)))
                    for p in active_explorers
                    if p.turn_started_at_seconds is not None
                ),
                default=0,
            )
            stride_s = max(150, grace_s)
            if (
                has_time_to_act
                and idle_empty_q_s >= grace_s
                and (
                    ckpt.seen_idle_empty_hw_watermark == 0
                    or idle_empty_q_s >= ckpt.seen_idle_empty_hw_watermark + stride_s
                )
            ):
                ckpt.seen_idle_empty_hw_watermark = idle_empty_q_s
                ckpt.unsnooze_role_members(pulses, "Explorer")
                rem_clause = f",remaining={int(rem_time)}s" if rem_time is not None else ""
                reasons.append(
                    f"idle_hardware_empty_queue_explorer_grind("
                    f"free_units={free_u}/{total_u},idle_seconds={idle_empty_q_s},"
                    f"grace_s={grace_s},max_explorer_step_s={max_step_age}{rem_clause})"
                )
    return reasons


def _resolve_idle_eval_units(
    q_metrics: Mapping[str, int | float | str] | None,
    *,
    foundation_ready: bool,
) -> tuple[int, int]:
    """Return `(free_units, total_units)` when evaluation foundation is ready and queue is empty."""
    if q_metrics is None or not foundation_ready:
        return (0, 0)
    non_def_q = int(q_metrics.get("non_deferred_queued_nodes") or 0)
    total_u = int(q_metrics.get("experiment_resource_units") or 0)
    free_u = int(q_metrics.get("free_experiment_units") or 0)
    if non_def_q > 0 or total_u <= 0 or free_u <= 0:
        return (0, 0)
    return (free_u, total_u)


def _has_live_workers_or_experiments(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    has_active_items: bool | None = None,
    inner_dir: Path | None = None,
) -> bool:
    """Return whether non-Coordinator workers or queued/running experiments are active."""
    if has_active_items or any(
        (p.role or "").strip().lower() != "coordinator" and p.member != "global/coordinator"
        for p in pulses
    ):
        return True
    if workflow.attached_parent is not None:
        active_leases = getattr(
            getattr(workflow.attached_parent, "experiments", None), "active_leases", None
        )
        if isinstance(active_leases, Mapping) and active_leases:
            return True
    for candidate_dir in (inner_dir,) if has_active_items is not None else (target_dir, inner_dir):
        if candidate_dir is not None and candidate_dir.is_dir():
            snap = workflow.target_monitor.snapshot(str(candidate_dir))
            if snap is not None and (
                snap.live_running_worker_agents > 0
                or snap.experimenting_items > 0
                or snap.queued_items > 0
            ):
                return True
    return False


def _extract_parked_member(reason: str) -> str:
    """Extract `member=<workgroup>/<agent>` from `explorer_reported_no_viable_direction(...)`."""
    idx = reason.find("member=")
    if idx < 0:
        return ""
    tail = reason[idx + len("member=") :]
    end = min((pos for sep in (",", ")", ";") if (pos := tail.find(sep)) >= 0), default=len(tail))
    return normalize_watchdog_member_key(tail[:end])


def _coalesce_deferred_park_reason(
    deferred_reasons: list[str],
    new_reason: str,
    *,
    parked_member: str,
) -> None:
    """Coalesce repeated non-urgent `explorer_reported_no_viable_direction` entries per seat."""
    if parked_member:
        deferred_reasons[:] = [
            existing
            for existing in deferred_reasons
            if not (
                existing.startswith("explorer_reported_no_viable_direction(")
                and _extract_parked_member(existing) == parked_member
            )
        ]
    if new_reason not in deferred_reasons:
        deferred_reasons.append(new_reason)


def _should_buffer_single_slot_park(
    target_dir: Path,
    *,
    state_rows: Sequence[Mapping[str, object]],
    pulses: Sequence[MemberInFlightPulse],
    items: Sequence[ExplorationItem],
    deferred_reasons: Sequence[str],
    incoming_member: str,
) -> bool:
    """Return `True` when a non-urgent single-seat park occurs while peer seats/experiments remain active."""
    explorer_rows = [
        r
        for r in state_rows
        if r.get("role") == "Explorer"
        and str(r.get("state") or "").lower() not in ("retired", "failed")
    ]
    total_slots = max(len(explorer_rows), read_active_explorer_slot_count(target_dir))
    if total_slots <= 1:
        return False
    parked_members = {
        m
        for r in deferred_reasons
        if r.startswith("explorer_reported_no_viable_direction(")
        and (m := _extract_parked_member(r))
    }
    if incoming_member:
        parked_members.add(incoming_member)
    if len(parked_members) * 2 >= total_slots:
        return False
    return any(
        it.status in ("exploring", "queued_for_experiment", "experimenting") for it in items
    ) or any(
        p.member not in parked_members
        and (p.role or "") in ("Explorer", "Experimenter")
        and p.state == "running"
        for p in pulses
    )
