# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only inner telemetry, macro-wave wake filtering, blind USD sanitization, and first-lap rollback recovery.

Separates pure observation, spend aggregation, stagnation/imbalance circuit breakers, and blind
Checker context sanitization from `RsiDefaultWorkflow` (`workflow.py`) and the supervision driver
(`supervision_loop.py`).
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    normalize_harness_usage_map,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.location import resolve_local_workflow_spec_dir
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    compute_settled_since_primary_advance,
    count_trailing_zero_hardware_retirements,
    has_canonical_valid_measurements,
    is_unprobed_draft_retirement,
    is_zero_hardware_local_retirement,
    item_settlement_order_key,
    measure_self_retire_escalation,
)
from forersi.workflow_runtimes.exploration_pool.task_state import read_reference_landmarks
from forersi.workflow_runtimes.handoffs.briefing import read_kick_respawn_counts
from forersi.workflow_runtimes.monitoring.activity_pulse import read_agent_state_rows
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    ProportionalPacingSnapshot,
    accumulate_role_spend_buckets,
    collect_richer_session_usage,
    resolve_session_proportional_pacing,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    SessionSnapshot,
    count_settled_candidates_behind_external_reference,
    count_settled_nodes_for_workflow_source,
    derive_session_checkin_horizon_seconds,
    matches_workflow_source,
    normalize_workflow_source_targets,
    read_active_explorer_slot_count,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    collect_session_telemetry_metrics,
    summarize_full_evaluation_durations,
)
from forersi.workflow_runtimes.runtime.session_records import read_workflow_session
from forersi.workflow_runtimes.runtime.subworkflows import discover_session_subworkflows
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflows.task.default.overlay import (
    ACTIVE_WORKFLOW_STATE_NAME,
    WORKFLOW_SWITCH_REQUEST_NAME,
    effective_active_workflow_dir,
    parse_workflow_switch_request,
    write_active_workflow_state,
    write_workflow_switch_request,
)

from .checkpoint import MIN_OUTER_WAKE_EVENTS, FirstLapHypothesis
from .inner_sessions import resolve_existing_inner_directories

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

__all__ = [
    "collect_managed_inner_usages",
    "collect_managed_inner_usages_from_refs",
    "combined_spend_telemetry",
    "compute_first_lap_slot_summary",
    "derive_inner_verification_horizon_seconds",
    "detect_inner_frontier_or_gap_stagnation",
    "evaluate_inner_process_imbalance_wakeups",
    "filter_macro_outer_wake_reasons",
    "has_settled_node_on_active_overlay",
    "read_inner_full_evaluation_summary",
    "read_inner_graduation_bytes",
    "read_inner_kick_counts",
    "read_inner_stagnation_watermarks",
    "read_settled_non_baseline_count",
    "recover_first_lap_switch_on_inner_fault",
    "resolve_inner_active_workflow_info",
    "revert_inner_workflow_if_active",
    "sanitize_inner_context_for_blind_checker",
]

_IMMEDIATE_OUTER_WAKE_PREFIXES: tuple[str, ...] = (
    "overlay_rolled_back",
    "overlay_rejected",
    "inner_session_",
    "inner_experiment_team_blocked",
    "inner_deterministic_eval_fault",
    "inner_stalled_experiment_queue",
    "inner_zero_eval_burn",
    "operator_",
    "coordinator_",
    "supervisor_kicked_respawn",
    "checker_rework_requested",
)
_STRUCTURAL_COOLDOWN_BYPASS_PREFIXES: tuple[str, ...] = (
    "inner_process_imbalance",
    "inner_landmark_gap_stagnation",
    "inner_frontier_stagnation",
    "inner_local_self_retire_stagnation",
)
_SESSION_MONITOR_STAGNATION_PREFIXES: tuple[str, ...] = (
    "frontier_stall_streak",
    "external_reference_lag_streak",
    "local_self_retire_without_promotion_streak",
    "zero_hardware_local_self_retire_streak",
)
_BLIND_CHECKER_SPEND_KEYS: frozenset[str] = frozenset(
    {
        "budget_status",
        "spend_telemetry",
        "cost_usd",
        "cost_budget",
        "cost_budget_usd",
        "outer_cost_usd",
        "managed_inner_cost_usd",
        "combined_cost_usd",
        "workers_cost_usd",
        "oversight_cost_usd",
        "knowledge_cost_usd",
    }
)


_BLIND_CHECKER_SPEND_KEY_TOKENS: frozenset[str] = frozenset(
    {"usd", "cost", "spend", "budget", "billing", "dollar", "dollars", "price"}
)
_BLIND_CHECKER_USD_TEXT_RE = re.compile(
    r"(?:\$\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*USD\b|\bUSD\s*\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


def _is_blind_checker_spend_key(raw_key: object) -> bool:
    """Return `True` when a mapping key names USD cost, spend, or budget telemetry."""
    lowered = str(raw_key).strip().lower()
    if lowered in _BLIND_CHECKER_SPEND_KEYS or lowered.endswith("_usd"):
        return True
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", lowered) if tok}
    return bool(tokens & _BLIND_CHECKER_SPEND_KEY_TOKENS)


# ------------------------------------------------------------------
# Blind Checker USD sanitization & first-lap rollback recovery
# ------------------------------------------------------------------


def sanitize_inner_context_for_blind_checker(
    raw_context: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return a deep copy of `inner_context` stripped of all USD cost and budget keys.

    Called by `run_blind_rsi_checker` before rendering `checker/pass2_evidence_and_verdict.j2`
    so blind `Checker` sees all technical evidence (locations, nodes, turns, tokens, durations,
    transcripts, artifacts) with zero `$` / `cost_usd` leakage.
    """
    if not raw_context:
        return {}

    def _scrub(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {
                key: _scrub(val) for key, val in obj.items() if not _is_blind_checker_spend_key(key)
            }
        if isinstance(obj, list):
            return [_scrub(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(_scrub(item) for item in obj)
        if isinstance(obj, str) and ("$" in obj or "usd" in obj.lower()):
            return _BLIND_CHECKER_USD_TEXT_RE.sub("[redacted]", obj)
        return obj

    cleaned = _scrub(raw_context)
    return cleaned if isinstance(cleaned, dict) else {}


_NON_CRASH_STOP_REASON_TOKENS: tuple[str, ...] = (
    "quota",
    "rate limit",
    "paused",
    "operator",
    "manual",
    "budget",
    "time_budget",
    "token_budget",
    "cost_budget",
    "stop requested",
    "user stop",
)


def _recover_first_lap_switch_on_disk(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    wake_reasons: Sequence[str],
    *,
    hyp: FirstLapHypothesis | None,
) -> tuple[str | None, bool]:
    """Perform off-loop disk inspection and rollback staging without mutating workflow checkpoint."""
    if inner_dir is None or not inner_dir.is_dir():
        return None, False
    runtime_dir = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME
    active_wf_path = runtime_dir / ACTIVE_WORKFLOW_STATE_NAME
    active_payload: dict[str, Any] = {}
    if active_wf_path.is_file():
        with suppress(OSError, json.JSONDecodeError):
            parsed = json.loads(active_wf_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                active_payload = parsed

    status = str(active_payload.get("status") or "").strip().lower()
    bare_reasons = [
        r.split("] ", 1)[-1] if r.startswith("[") and "] " in r else r for r in wake_reasons
    ]

    if status in ("rolled_back", "rejected") or any(
        r.startswith(("overlay_rolled_back", "overlay_rejected")) for r in bare_reasons
    ):
        failed_dir = str(
            active_payload.get("workflow_dir") or (hyp.switched_workflow_dir if hyp else "")
        )
        fallback_dir = str(
            active_payload.get("fallback_dir")
            or active_payload.get("previous_workflow_dir")
            or "base workflow"
        )
        err_excerpt = " ".join(str(active_payload.get("error") or "").split())[:260]
        return (
            f"Inner `.workflow-switch` candidate `{failed_dir}` was automatically {status or 'rolled_back'} "
            f"to `{fallback_dir}` without stalling the inner session"
            + (f" ({err_excerpt})." if err_excerpt else ".")
        ), (hyp is not None)

    if hyp is None or has_settled_node_on_active_overlay(inner_dir, hyp):
        return None, False

    inner_record: Mapping[str, Any] | None = None
    with suppress(OSError, ValueError, KeyError, TypeError):
        parsed_rec = read_workflow_session(inner_dir)
        if isinstance(parsed_rec, Mapping):
            inner_record = parsed_rec
    if inner_record is None:
        wf_json_path = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
        if wf_json_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                raw_wf = json.loads(wf_json_path.read_text(encoding="utf-8"))
                if isinstance(raw_wf, Mapping):
                    inner_record = raw_wf
    if not isinstance(inner_record, Mapping):
        return None, False
    inner_state = str(inner_record.get("state") or "").strip().lower()
    stop_reason_low = str(inner_record.get("stop_reason") or "").strip().lower()
    if inner_state != WorkflowState.FAILED.value:
        return None, False
    if any(token in stop_reason_low for token in _NON_CRASH_STOP_REASON_TOKENS):
        return None, False

    active_dir = str(active_payload.get("workflow_dir") or "").strip()
    if active_dir and active_dir != hyp.switched_workflow_dir.strip():
        return None, False

    fallback_target = _resolve_stable_fallback_workflow_dir(
        workflow,
        active_payload,
        suspect_dir=hyp.switched_workflow_dir,
    )
    if fallback_target is None:
        return None, False

    runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Inner is already stopped in `failed` state: persist `rolled_back` in `active_workflow.json`
    # and clear any stray `.workflow-switch` so `WorkflowOverlayController.restore_active_overlay()`
    # restores `fallback_target` once on resume without `WorkflowOverlayController.watch_switches()`
    # overwriting it.
    (runtime_dir / WORKFLOW_SWITCH_REQUEST_NAME).unlink(missing_ok=True)
    write_active_workflow_state(
        inner_dir,
        host_workflow_spec=str(active_payload.get("host_workflow_spec") or "task-default"),
        status="rolled_back",
        workflow_dir=Path(hyp.switched_workflow_dir),
        class_name=str(active_payload.get("class_name") or ""),
        fallback_dir=fallback_target,
        previous_dir=fallback_target,
        error=(
            f"Outer L2 auto-rollback after first-lap inner crash "
            f"(state={inner_state}, stop_reason={stop_reason_low or 'unrecorded'})"
        ),
        switched_at_elapsed_seconds=float(active_payload.get("switched_at_elapsed_seconds") or 0.0),
        snapshot_portable=False,
    )
    logger.warning(
        "Outer L2 auto-rolled back first-lap `.workflow-switch` {} -> {} after inner state=failed ({})",
        hyp.switched_workflow_dir,
        fallback_target,
        stop_reason_low or bare_reasons,
    )
    return (
        f"First-lap inner crash confirmed (`state=failed`, 0 settled nodes on "
        f"`{hyp.switched_workflow_dir}`); marked `active_workflow.json` `rolled_back` to stable "
        f"`{fallback_target}` for clean resume."
    ), True


async def recover_first_lap_switch_on_inner_fault(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    wake_reasons: Sequence[str],
) -> str | None:
    """Detect or atomically stage `<1ms` `.workflow-switch` rollback when a first-lap overlay fails.

    Called by `run_supervision_subflow` right after `SLEEP_MONITOR_INNER` wakes. Offloads pure disk
    inspection and rollback file writes to `asyncio.to_thread`, while keeping `workflow.checkpoint`
    mutations and `save_checkpoint()` strictly on the workflow event-loop thread.
    """
    hyp = workflow.checkpoint.first_lap_hypothesis
    notice, should_clear_hyp = await asyncio.to_thread(
        _recover_first_lap_switch_on_disk,
        workflow,
        inner_dir,
        tuple(wake_reasons),
        hyp=hyp,
    )
    if should_clear_hyp and workflow.checkpoint.first_lap_hypothesis == hyp:
        workflow.checkpoint.first_lap_hypothesis = None
        workflow.save_checkpoint()
    return notice


def _collect_retired_workspace_dirs(workflow: RsiDefaultWorkflow) -> set[Path]:
    """Return resolved workspace paths belonging to `retired` outer workflow candidates."""
    retired_dirs: set[Path] = set()
    for item in workflow.exploration_pool.list():
        if item.status == "retired" and item.code_workspace_path:
            with suppress(OSError):
                retired_dirs.add(Path(item.code_workspace_path).resolve())
    return retired_dirs


def revert_inner_workflow_if_active(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    retired_candidate_id: str | None,
    *,
    reason: str = "",
    wait_for_confirmation: bool = True,
    confirmation_timeout_seconds: float = 8.0,
) -> Path | None:
    """Safely cancel pending `.workflow-switch` or roll back active inner overlay for `retired_candidate_id`.

    Called BEFORE retiring `retired_candidate_id` in `ExplorationPool` so the outer background
    reclaimer never deletes a directory still mounted by the inner host. Writes an explicit
    `action="rollback"` `.workflow-switch` request when the inner host is running and waits briefly
    for confirmation (or updates `active_workflow.json` directly when the inner host is stopped).
    """
    cid = (retired_candidate_id or "").strip().lstrip("#")
    if not cid or cid == BASELINE_ID:
        return None
    try:
        cand = workflow.exploration_pool.get(cid)
    except FileNotFoundError:
        return None
    if not cand.code_workspace_path:
        return None
    retired_dir = Path(cand.code_workspace_path).resolve()
    retired_dirs = _collect_retired_workspace_dirs(workflow)
    retired_dirs.add(retired_dir)

    target_dirs: list[Path] = []
    if inner_dir is not None and inner_dir.is_dir():
        target_dirs.append(inner_dir.resolve())
    output_root = workflow.session_directory.parent.resolve()
    for ref in workflow.checkpoint.candidate_inner_sessions.get(cid, ()):
        expanded_ref = safe_expanduser(ref)
        if expanded_ref is None:
            continue
        cand_inner = (
            expanded_ref.resolve() if expanded_ref.is_absolute() else (output_root / ref).resolve()
        )
        if cand_inner.is_dir() and cand_inner not in target_dirs:
            target_dirs.append(cand_inner)

    reverted_to: Path | None = None
    live_confirmation_targets: list[tuple[Path, Path]] = []
    for target_dir in target_dirs:
        runtime_dir = target_dir / WorkflowConfig.RUNTIME_DIR_NAME
        active_wf_path = runtime_dir / ACTIVE_WORKFLOW_STATE_NAME
        switch_path = runtime_dir / WORKFLOW_SWITCH_REQUEST_NAME

        active_payload: dict[str, Any] = {}
        if active_wf_path.is_file():
            with suppress(OSError, json.JSONDecodeError):
                parsed = json.loads(active_wf_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    active_payload = parsed

        effective_active_dir = effective_active_workflow_dir(active_payload)
        active_matches = effective_active_dir is not None and effective_active_dir == retired_dir

        pending_dir: Path | None = None
        if switch_path.is_file():
            with suppress(OSError):
                pending_req = parse_workflow_switch_request(
                    switch_path.read_text(encoding="utf-8", errors="replace")
                )
                if pending_req is not None:
                    pending_dir = pending_req.workflow_dir.expanduser().resolve()
        pending_matches = pending_dir is not None and pending_dir == retired_dir

        if not active_matches and not pending_matches:
            continue

        if pending_matches and not active_matches:
            switch_path.unlink(missing_ok=True)
            logger.info(
                "Cancelled unconsumed `.workflow-switch` on {} for retired #{} ({}); kept active overlay intact.",
                target_dir.name,
                cid,
                retired_dir,
            )
            continue

        if (
            pending_dir is not None
            and not pending_matches
            and pending_dir.is_dir()
            and pending_dir not in retired_dirs
        ):
            logger.info(
                "Preserved newer non-retired `.workflow-switch` ({}) on {} while retiring #{}.",
                pending_dir,
                target_dir.name,
                cid,
            )
            continue

        fallback_target = _resolve_stable_fallback_workflow_dir(
            workflow,
            active_payload,
            suspect_dir=str(retired_dir),
            retired_dirs=retired_dirs,
        )
        if fallback_target is None:
            continue

        inner_rec = read_workflow_session(target_dir)
        inner_running = (
            isinstance(inner_rec, Mapping)
            and str(inner_rec.get("state") or "").strip().lower() == WorkflowState.RUNNING.value
        )
        clean_reason = " ".join(reason.split())[:240] or f"Retired candidate #{cid}"
        if inner_running:
            write_workflow_switch_request(
                target_dir,
                action="rollback",
                workflow_dir=fallback_target,
                revoked_workflow_dir=retired_dir,
                reason=clean_reason,
            )
            live_confirmation_targets.append((target_dir, retired_dir))
            logger.info(
                "Staged explicit rollback `.workflow-switch` on {} before retiring #{}: {} -> {} ({})",
                target_dir.name,
                cid,
                retired_dir,
                fallback_target,
                clean_reason[:160],
            )
        else:
            switch_path.unlink(missing_ok=True)
            active_status = str(active_payload.get("status") or "").strip().lower()
            revoked_snapshot_dir: Path | None = None
            fallback_snapshot_dir: Path | None = None
            revoked_class_name = ""
            if active_status == "active":
                raw_snap = str(active_payload.get("snapshot_dir") or "").strip()
                if raw_snap:
                    revoked_snapshot_dir = Path(raw_snap)
                revoked_class_name = str(active_payload.get("class_name") or "")
                raw_prev_wf = str(active_payload.get("previous_workflow_dir") or "").strip()
                raw_prev_snap = str(active_payload.get("previous_snapshot_dir") or "").strip()
                if (
                    raw_prev_wf
                    and raw_prev_snap
                    and (expanded_prev_wf := safe_expanduser(raw_prev_wf)) is not None
                ):
                    with suppress(OSError):
                        if expanded_prev_wf.resolve() == fallback_target.resolve():
                            fallback_snapshot_dir = Path(raw_prev_snap)
            elif active_status in ("rolled_back", "rejected"):
                raw_fb_snap = str(active_payload.get("fallback_snapshot_dir") or "").strip()
                if raw_fb_snap:
                    revoked_snapshot_dir = Path(raw_fb_snap)
            write_active_workflow_state(
                target_dir,
                host_workflow_spec=str(active_payload.get("host_workflow_spec") or "task-default"),
                status="rolled_back",
                workflow_dir=retired_dir,
                snapshot_dir=revoked_snapshot_dir,
                class_name=revoked_class_name,
                fallback_dir=fallback_target,
                fallback_snapshot_dir=fallback_snapshot_dir,
                previous_dir=fallback_target,
                error=clean_reason,
                switched_at_elapsed_seconds=float(
                    active_payload.get("switched_at_elapsed_seconds") or 0.0
                ),
                snapshot_portable=False,
            )
            logger.info(
                "Marked stopped inner {} `active_workflow.json` rolled_back before retiring #{}: {} -> {}",
                target_dir.name,
                cid,
                retired_dir,
                fallback_target,
            )
        if reverted_to is None:
            reverted_to = fallback_target

    if wait_for_confirmation and live_confirmation_targets and confirmation_timeout_seconds > 0.0:
        deadline = time.monotonic() + float(confirmation_timeout_seconds)
        pending_confirm = list(live_confirmation_targets)
        while pending_confirm and time.monotonic() < deadline:
            still_waiting: list[tuple[Path, Path]] = []
            for target_dir, bad_dir in pending_confirm:
                rec = read_workflow_session(target_dir)
                if not isinstance(rec, Mapping) or (
                    str(rec.get("state") or "").strip().lower() != WorkflowState.RUNNING.value
                ):
                    continue
                runtime_dir = target_dir / WorkflowConfig.RUNTIME_DIR_NAME
                switch_path = runtime_dir / WORKFLOW_SWITCH_REQUEST_NAME
                active_wf_path = runtime_dir / ACTIVE_WORKFLOW_STATE_NAME
                still_active_bad = False
                if active_wf_path.is_file():
                    with suppress(OSError, json.JSONDecodeError):
                        parsed = json.loads(active_wf_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            eff_after = effective_active_workflow_dir(parsed)
                            still_active_bad = eff_after is not None and eff_after == bad_dir
                if switch_path.is_file() or still_active_bad:
                    still_waiting.append((target_dir, bad_dir))
            if not still_waiting:
                break
            pending_confirm = still_waiting
            time.sleep(0.1)
    return reverted_to


def _resolve_stable_fallback_workflow_dir(
    workflow: RsiDefaultWorkflow,
    active_payload: Mapping[str, Any],
    *,
    suspect_dir: str,
    retired_dirs: set[Path] | None = None,
) -> Path | None:
    """Resolve the prior non-retired stable workflow directory (`previous_workflow_dir`, latest mature, or `#0`)."""
    expanded_suspect = safe_expanduser(suspect_dir.strip()) if suspect_dir.strip() else None
    suspect = expanded_suspect.resolve() if expanded_suspect is not None else None
    excluded = (
        set(retired_dirs) if retired_dirs is not None else _collect_retired_workspace_dirs(workflow)
    )
    if suspect is not None:
        excluded.add(suspect)
    active_status = str(active_payload.get("status") or "").strip().lower()
    if active_status in ("rolled_back", "rejected"):
        rejected_wf = str(active_payload.get("workflow_dir") or "").strip()
        if rejected_wf and (expanded_rejected := safe_expanduser(rejected_wf)) is not None:
            with suppress(OSError):
                excluded.add(expanded_rejected.resolve())

    raw_prev = str(active_payload.get("previous_workflow_dir") or "").strip()
    if raw_prev and (expanded_prev := safe_expanduser(raw_prev)) is not None:
        with suppress(OSError):
            prev_resolved = expanded_prev.resolve()
            if prev_resolved.is_dir() and prev_resolved not in excluded:
                return prev_resolved
    mature_dirs = [
        Path(it.code_workspace_path).resolve()
        for it in reversed(workflow.exploration_pool.list())
        if it.status == "mature"
        and it.code_workspace_path
        and Path(it.code_workspace_path).is_dir()
        and Path(it.code_workspace_path).resolve() not in excluded
    ]
    if mature_dirs:
        return mature_dirs[0]
    base_dir = workflow.baseline_workspace_path()
    if base_dir is not None and base_dir not in excluded:
        return base_dir
    return None


# ------------------------------------------------------------------
# Combined spend aggregation & inner duration calibration
# ------------------------------------------------------------------


def collect_managed_inner_usages_from_refs(
    session_directory: Path,
    managed_inner_refs: Sequence[str],
) -> tuple[TokenUsage, dict[str, TokenUsage], dict[Path, SessionUsageSummary]]:
    """Collect `TokenUsage` totals across managed inner session refs using immutable read-only inputs."""
    if not managed_inner_refs:
        return TokenUsage(), {}, {}
    subworkflow_dirs = {
        b.directory.resolve() for b in discover_session_subworkflows(session_directory)
    }
    usage_by_dir: dict[Path, SessionUsageSummary] = {}
    extra_total = TokenUsage()
    extra_by_harness: dict[str, TokenUsage] = {}
    for resolved in resolve_existing_inner_directories(
        session_directory,
        managed_inner_refs,
    ):
        if resolved in subworkflow_dirs:
            continue
        chosen = collect_richer_session_usage(resolved)
        usage_by_dir[resolved] = chosen
        extra_total = extra_total.add(chosen.total)
        for hk, hu in normalize_harness_usage_map(chosen.by_harness).items():
            extra_by_harness[hk] = extra_by_harness.get(hk, TokenUsage()).add(hu)
    return extra_total, extra_by_harness, usage_by_dir


def collect_managed_inner_usages(
    workflow: RsiDefaultWorkflow,
) -> tuple[TokenUsage, dict[str, TokenUsage], dict[Path, SessionUsageSummary]]:
    """Collect `TokenUsage` totals across detached managed inner sessions."""
    return collect_managed_inner_usages_from_refs(
        workflow.session_directory,
        tuple(workflow.checkpoint.managed_inner_sessions),
    )


def combined_spend_telemetry(workflow: RsiDefaultWorkflow) -> dict[str, object]:
    """Return outer, managed-inner, combined, and workers-vs-oversight/knowledge spend telemetry."""
    outer = workflow.cached_usage_summary or workflow.collect_usage()
    inner_total, _, inner_by_dir = collect_managed_inner_usages(workflow)
    worker_usage = TokenUsage()
    oversight_usage = TokenUsage()
    role_buckets: dict[str, TokenUsage] = {}
    is_coupled = bool(inner_by_dir)
    worker_usage, oversight_usage = accumulate_role_spend_buckets(
        outer,
        layer_is_outer=True,
        is_coupled=is_coupled,
        worker_usage=worker_usage,
        oversight_usage=oversight_usage,
        role_buckets=role_buckets,
    )
    for inner_summary in inner_by_dir.values():
        worker_usage, oversight_usage = accumulate_role_spend_buckets(
            inner_summary,
            layer_is_outer=False,
            is_coupled=True,
            worker_usage=worker_usage,
            oversight_usage=oversight_usage,
            role_buckets=role_buckets,
        )
    knowledge_usage = TokenUsage()
    for role_label, bucket in role_buckets.items():
        if role_label.lower().endswith("knowledge"):
            knowledge_usage = knowledge_usage.add(bucket)

    combined_cost = outer.total.cost_usd + inner_total.cost_usd
    combined_tokens = outer.total.total_tokens + inner_total.total_tokens
    denom_cost = worker_usage.cost_usd + oversight_usage.cost_usd + knowledge_usage.cost_usd
    denom_tok = (
        worker_usage.total_tokens + oversight_usage.total_tokens + knowledge_usage.total_tokens
    )
    if denom_cost > 0.0:
        workers_pct = round(worker_usage.cost_usd / denom_cost * 100.0, 1)
        oversight_pct = round(oversight_usage.cost_usd / denom_cost * 100.0, 1)
        knowledge_pct = round(knowledge_usage.cost_usd / denom_cost * 100.0, 1)
        outer_pct = (
            round(outer.total.cost_usd / combined_cost * 100.0, 1) if combined_cost > 0.0 else 0.0
        )
    elif denom_tok > 0:
        workers_pct = round(worker_usage.total_tokens / denom_tok * 100.0, 1)
        oversight_pct = round(oversight_usage.total_tokens / denom_tok * 100.0, 1)
        knowledge_pct = round(knowledge_usage.total_tokens / denom_tok * 100.0, 1)
        outer_pct = (
            round(outer.total.total_tokens / combined_tokens * 100.0, 1)
            if combined_tokens > 0
            else 0.0
        )
    else:
        workers_pct = 0.0
        oversight_pct = 0.0
        knowledge_pct = 0.0
        outer_pct = 0.0

    rev = workflow.task.current_task
    cost_budget = (
        float(rev.task_submission.constraints.cost_budget)
        if rev is not None and rev.task_submission.constraints.cost_budget is not None
        else None
    )
    time_budget = (
        float(rev.task_submission.constraints.time_budget)
        if rev is not None and rev.task_submission.constraints.time_budget is not None
        else None
    )
    return {
        "outer_active_seconds": round(workflow.task.elapsed_seconds, 1),
        "outer_turns": outer.total.turns,
        "outer_tokens": outer.total.total_tokens,
        "outer_cost_usd": round(outer.total.cost_usd, 4),
        "outer_share_pct": outer_pct,
        "managed_inner_tokens": inner_total.total_tokens,
        "managed_inner_cost_usd": round(inner_total.cost_usd, 4),
        "combined_tokens": combined_tokens,
        "combined_cost_usd": round(combined_cost, 4),
        "cost_budget_usd": cost_budget,
        "time_budget_seconds": time_budget,
        "workers_tokens": worker_usage.total_tokens,
        "workers_cost_usd": round(worker_usage.cost_usd, 4),
        "workers_share_pct": workers_pct,
        "oversight_tokens": oversight_usage.total_tokens,
        "oversight_cost_usd": round(oversight_usage.cost_usd, 4),
        "oversight_share_pct": oversight_pct,
        "knowledge_tokens": knowledge_usage.total_tokens,
        "knowledge_cost_usd": round(knowledge_usage.cost_usd, 4),
        "knowledge_share_pct": knowledge_pct,
        "non_execution_share_pct": round(oversight_pct + knowledge_pct, 1),
    }


def read_inner_full_evaluation_summary(inner_dir: Path | None) -> tuple[float | None, str]:
    """Read `(median_full_node_seconds, prose_summary)` for settled valid full evaluations in `inner_dir`."""
    if (
        inner_dir is None
        or not (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        return None, "no settled full evaluations yet"
    with suppress(OSError, sqlite3.Error, ValueError):
        inner_items = ExplorationPool(inner_dir, read_only=True).list()
        return summarize_full_evaluation_durations(inner_items)
    return None, "no settled full evaluations yet"


def derive_inner_verification_horizon_seconds(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    *,
    fallback_elapsed_seconds: float = 0.0,
) -> int | None:
    """Derive a node-lifecycle-scaled re-check horizon so fast evals never cause rapid-fire outer reviews."""
    if inner_dir is None or not inner_dir.is_dir():
        return None
    full_node_p50, _ = read_inner_full_evaluation_summary(inner_dir)
    snap = workflow.inner_monitor.snapshot(str(inner_dir))
    snap_node_p50 = (
        snap.settled_node_p50_seconds
        if snap is not None and snap.settled_node_p50_seconds > 0
        else None
    )
    pacing = resolve_session_proportional_pacing(
        workflow.session_directory,
        active_seconds=fallback_elapsed_seconds or None,
        node_duration_p50_seconds=full_node_p50 or snap_node_p50,
        companion_session_directory=inner_dir,
    )
    derived_snap = derive_session_checkin_horizon_seconds(
        snap,
        fallback_elapsed_seconds=fallback_elapsed_seconds,
    )
    return max(
        pacing.outer_verification_horizon_seconds,
        int(derived_snap) if derived_snap is not None and derived_snap > 0 else 0,
    )


# ------------------------------------------------------------------
# Macro-wave wake filters, stagnation, imbalance, and first-lap slot probes
# ------------------------------------------------------------------


def read_inner_graduation_bytes(inner_dir: Path | None) -> int:
    """Return byte length of `<inner>/shared/upstream_graduation.md`, or `0` when absent."""
    if inner_dir is None:
        return 0
    grad_file = inner_dir / "shared" / "upstream_graduation.md"
    if not grad_file.is_file():
        return 0
    with suppress(OSError):
        return max(0, int(grad_file.stat().st_size))
    return 0


def read_inner_kick_counts(inner_dir: Path | None) -> dict[str, int]:
    """Read per-member `kick_respawn` counts from `<inner>/runtime/workflow`."""
    if inner_dir is None or not inner_dir.is_dir():
        return {}
    wf_runtime = (
        inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
    )
    return dict(read_kick_respawn_counts(wf_runtime))


def _compute_effective_local_retire_streak(
    items: Sequence[Any],
    *,
    active_explorer_slots: int,
) -> int:
    """Return the active local/zero-hardware self-retire escalation streak, or `0` below threshold."""
    slots = max(1, int(active_explorer_slots))
    self_retire_streak = measure_self_retire_escalation(items, active_explorer_slots=slots)
    zero_hw_streak = count_trailing_zero_hardware_retirements(items)
    zero_hw_threshold = max(MIN_OUTER_WAKE_EVENTS, slots)
    return max(
        self_retire_streak,
        zero_hw_streak if zero_hw_streak >= zero_hw_threshold else 0,
    )


def read_inner_stagnation_watermarks(inner_dir: Path | None) -> tuple[int, int]:
    """Read `(hardware_settled_non_baseline_count, effective_local_retire_streak)` for `inner_dir`."""
    if (
        inner_dir is None
        or not (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        return 0, 0
    with suppress(OSError, sqlite3.Error, ValueError):
        items = ExplorationPool(inner_dir, read_only=True).list()
        settled_count = sum(
            1
            for item in items
            if item.exploration_id != BASELINE_ID
            and item.reused_from is None
            and item.status in ("mature", "retired", "rejected")
            and not is_unprobed_draft_retirement(item)
            and not is_zero_hardware_local_retirement(item)
        )
        inner_slots = max(1, read_active_explorer_slot_count(inner_dir))
        local_streak = _compute_effective_local_retire_streak(
            items,
            active_explorer_slots=inner_slots,
        )
        return settled_count, local_streak
    return 0, 0


def read_settled_non_baseline_count(inner_dir: Path | None) -> int:
    """Return the count of substantive settled (`mature`, `retired`, `rejected`) non-`#0` nodes in `inner_dir`."""
    if (
        inner_dir is None
        or not (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        return 0
    with suppress(OSError, sqlite3.Error, ValueError):
        return sum(
            1
            for item in ExplorationPool(inner_dir, read_only=True).list()
            if item.exploration_id != BASELINE_ID
            and item.reused_from is None
            and item.status in ("mature", "retired", "rejected")
            and not is_unprobed_draft_retirement(item)
            and not is_zero_hardware_local_retirement(item)
        )
    return 0


def has_settled_node_on_active_overlay(
    inner_dir: Path | None,
    hypothesis: FirstLapHypothesis,
) -> bool:
    """Return `True` once at least one node executing on `hypothesis.switched_workflow_dir` settles."""
    target_dir = hypothesis.switched_workflow_dir.strip()
    if not target_dir:
        return True
    return count_settled_nodes_for_workflow_source(inner_dir, target_dir) > 0


def detect_inner_frontier_or_gap_stagnation(inner_dir: Path | None) -> str | None:
    """Detect inner hardware-evaluated frontier stagnation, sub-floor micro-tweak plateaus, or local self-retire streaks."""
    if (
        inner_dir is None
        or not (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        return None
    with suppress(OSError, sqlite3.Error, ValueError):
        pool = ExplorationPool(inner_dir, read_only=True)
        items = pool.list()
        hardware_settled = [
            item
            for _, item in sorted(
                enumerate(items),
                key=lambda entry: item_settlement_order_key(entry[0], entry[1]),
            )
            if item.exploration_id != BASELINE_ID
            and item.reused_from is None
            and item.status in ("mature", "retired", "rejected")
            and not is_unprobed_draft_retirement(item)
            and not is_zero_hardware_local_retirement(item)
        ]
        landmarks = read_reference_landmarks(inner_dir)
        if len(hardware_settled) >= MIN_OUTER_WAKE_EVENTS:
            trailing = hardware_settled[-MIN_OUTER_WAKE_EVENTS:]
            if all(
                item.status != "mature" or not has_canonical_valid_measurements(item)
                for item in trailing
            ):
                return (
                    f"inner_frontier_stagnation(trailing_hardware_settled_without_valid_promotion="
                    f"{[it.exploration_id for it in trailing]})"
                )
            stagnant_since_advance = compute_settled_since_primary_advance(
                items,
                landmarks=landmarks,
            )
            if stagnant_since_advance >= MIN_OUTER_WAKE_EVENTS:
                return (
                    f"inner_landmark_gap_stagnation(settled_since_primary_advance="
                    f"{stagnant_since_advance},recent={[it.exploration_id for it in trailing]})"
                )
            ref_lag = count_settled_candidates_behind_external_reference(inner_dir, items)
            if ref_lag >= MIN_OUTER_WAKE_EVENTS:
                return f"inner_landmark_gap_stagnation(settled_behind_reference={ref_lag})"

        active_slots = read_active_explorer_slot_count(inner_dir)
        self_retire_streak = measure_self_retire_escalation(
            items, active_explorer_slots=active_slots
        )
        if self_retire_streak:
            return (
                f"inner_local_self_retire_stagnation(streak={self_retire_streak},"
                f"slots={active_slots})"
            )
        zero_hw_streak = count_trailing_zero_hardware_retirements(items)
        if zero_hw_streak >= max(MIN_OUTER_WAKE_EVENTS, active_slots):
            return (
                f"zero_hardware_local_self_retire_streak(streak={zero_hw_streak},"
                f"slots={active_slots})"
            )
    return None


def evaluate_inner_process_imbalance_wakeups(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    *,
    pacing: ProportionalPacingSnapshot | None = None,
    spend_telemetry: Mapping[str, object] | None = None,
    last_zero_eval_burn_bucket: int | None = None,
    last_process_imbalance_bucket: int | None = None,
    last_deterministic_fault_reason: str | None = None,
    last_stalled_queue_bucket: int | None = None,
) -> tuple[list[str], int | None, int | None, str | None, int | None]:
    """Read-only check for genuine inner stalls and pipeline faults on `inner_dir` without mutating state."""
    if inner_dir is None or not inner_dir.is_dir():
        return [], None, None, None, None
    rec = read_workflow_session(inner_dir)
    if not isinstance(rec, Mapping) or rec.get("state") != WorkflowState.RUNNING.value:
        return [], None, None, None, None

    try:
        metrics = collect_session_telemetry_metrics(inner_dir)
    except Exception:
        return [], None, None, None, None

    uses_eval = bool(int(metrics.get("uses_eval_pool") or 0))
    if not uses_eval:
        return [], None, None, None, None

    elapsed_s = int(metrics.get("elapsed_seconds") or 0)
    formal_evals = int(metrics.get("formal_evaluations") or 0)
    inner_cost = float(metrics.get("total_cost_usd") or 0.0)
    off_node_pct = float(metrics.get("off_node_spend_share_pct") or 0.0)
    hw_idle_pct = float(metrics.get("eval_hardware_idle_pct") or 0.0)
    recent_window_s = float(metrics.get("recent_window_seconds") or 0.0)
    raw_recent_hw_idle = metrics.get("recent_eval_hardware_idle_pct")
    recent_hw_idle_pct = (
        float(raw_recent_hw_idle)
        if raw_recent_hw_idle is not None and not isinstance(raw_recent_hw_idle, bool)
        else hw_idle_pct
    )
    recent_settled = int(metrics.get("recent_settled_nodes") or 0)
    recent_hw_settled = int(metrics.get("recent_hardware_settled_nodes") or 0)
    recent_zd_nodes = int(metrics.get("recent_zero_diff_retired_nodes") or 0)
    recent_zd_ratio_pct = float(metrics.get("recent_zero_diff_retired_ratio_pct") or 0.0)
    zd_nodes = int(metrics.get("zero_diff_retired_nodes") or 0)
    zd_spend_pct = float(metrics.get("zero_diff_retired_spend_share_pct") or 0.0)
    total_units = int(metrics.get("experiment_resource_units") or 0)
    active_slots = max(1, read_active_explorer_slot_count(inner_dir))

    eff_pacing = pacing or resolve_session_proportional_pacing(
        workflow.session_directory,
        active_seconds=workflow.task.elapsed_seconds,
        companion_session_directory=inner_dir,
    )
    spend = spend_telemetry if spend_telemetry is not None else workflow.combined_spend_telemetry()
    raw_cap = spend.get("cost_budget_usd") if isinstance(spend, Mapping) else None
    cost_cap = (
        float(raw_cap)
        if isinstance(raw_cap, int | float)
        and not isinstance(raw_cap, bool)
        and float(raw_cap) > 0.0
        else 65.0
    )
    spend_ratio = inner_cost / max(1.0, cost_cap)
    window_sec = max(240, eff_pacing.cold_start_stall_seconds)

    prior_zero_bucket = (
        last_zero_eval_burn_bucket
        if last_zero_eval_burn_bucket is not None
        else workflow.checkpoint.last_zero_eval_burn_bucket
    )
    prior_imbalance_bucket = (
        last_process_imbalance_bucket
        if last_process_imbalance_bucket is not None
        else workflow.checkpoint.last_process_imbalance_bucket
    )
    prior_det_fault = (
        last_deterministic_fault_reason
        if last_deterministic_fault_reason is not None
        else workflow.checkpoint.last_inner_deterministic_fault_reason
    )
    prior_stalled_bucket = (
        last_stalled_queue_bucket
        if last_stalled_queue_bucket is not None
        else workflow.checkpoint.last_inner_stalled_queue_bucket
    )

    triggers: list[str] = []
    det_fault = str(metrics.get("deterministic_fault_reason") or "").strip()
    next_det_fault: str | None = None
    if not det_fault:
        if prior_det_fault:
            next_det_fault = ""
    elif det_fault != prior_det_fault:
        next_det_fault = det_fault
        safe_det = det_fault[:180].replace("(", "[").replace(")", "]")
        triggers.append(f"inner_deterministic_eval_fault(reason={safe_det})")

    non_def_q = int(metrics.get("non_deferred_queued_nodes") or 0)
    exp_running = int(metrics.get("experimenting_nodes") or 0)
    stalled_q_s = int(metrics.get("stalled_queue_seconds") or 0)
    interrupted_leases = int(metrics.get("interrupted_leases") or 0)
    next_stalled_bucket: int | None = None
    if non_def_q > 0 and exp_running == 0:
        stall_stride = max(180, window_sec // 2)
        inner_exp_advancing = any(
            str(row.get("role") or "") == "Experimenter"
            and str(row.get("state") or "").strip().lower() == "running"
            and str(row.get("step") or "").strip().lower()
            in (
                "run_experiment",
                "check_experiments",
                "study_environment",
                "deterministic_fault_repair",
            )
            for row in read_agent_state_rows(inner_dir)
        )
        effective_stall_stride = stall_stride * 2 if inner_exp_advancing else stall_stride
        if stalled_q_s >= effective_stall_stride:
            stall_bucket = 1 + (stalled_q_s // stall_stride)
            if stall_bucket > prior_stalled_bucket:
                next_stalled_bucket = stall_bucket
                triggers.append(
                    f"inner_stalled_experiment_queue("
                    f"queued={non_def_q},running=0,interrupted_leases={interrupted_leases},"
                    f"stalled_seconds={stalled_q_s})"
                )
    elif prior_stalled_bucket != 0:
        next_stalled_bucket = 0

    next_zero_bucket: int | None = None
    if formal_evals == 0:
        spend_bucket = int(spend_ratio // 0.12)
        time_bucket = elapsed_s // window_sec
        zero_bucket = max(spend_bucket, time_bucket)
        if zero_bucket >= 1 and zero_bucket > prior_zero_bucket:
            next_zero_bucket = zero_bucket
            triggers.append(
                f"inner_zero_eval_burn(formal_evals=0,inner_cost=${inner_cost:.2f},"
                f"spend_ratio={spend_ratio:.0%},elapsed={elapsed_s}s)"
            )
    else:
        next_zero_bucket = 0

    imbalance_window = max(300, round(window_sec * eff_pacing.outer_overhead_dilation))
    imbalance_bucket = int(spend_ratio // 0.15) + (elapsed_s // imbalance_window)
    has_recent_window = recent_window_s >= min(300.0, imbalance_window * 0.5)
    effective_hw_idle_pct = recent_hw_idle_pct if has_recent_window else hw_idle_pct
    high_hw_idle = (
        total_units > 0 and effective_hw_idle_pct >= 85.0 and elapsed_s >= imbalance_window
    )
    zd_min_nodes = max(3, min(6, active_slots))
    high_zero_diff_churn = (
        zd_nodes >= zd_min_nodes
        and zd_spend_pct >= 15.0
        and (recent_zd_nodes >= 2 or effective_hw_idle_pct >= 80.0)
    ) or (recent_settled >= zd_min_nodes and recent_zd_ratio_pct >= 60.0 and recent_hw_settled == 0)
    high_inner_off_node_stall = off_node_pct >= 78.0 and (formal_evals == 0 or high_hw_idle)
    next_imbalance_bucket: int | None = None
    if (
        elapsed_s >= imbalance_window
        and (inner_cost >= 4.0 or spend_ratio >= 0.10 or high_zero_diff_churn)
        and (high_inner_off_node_stall or high_hw_idle or high_zero_diff_churn)
        and imbalance_bucket > prior_imbalance_bucket
    ):
        next_imbalance_bucket = imbalance_bucket
        recent_win_m = max(1, round(recent_window_s / 60.0)) if recent_window_s >= 60.0 else 0
        hw_label = (
            f"recent_{recent_win_m}m_hw_idle={recent_hw_idle_pct:.0f}%/cum={hw_idle_pct:.0f}%"
            if recent_win_m > 0
            else f"hw_idle={hw_idle_pct:.0f}%"
        )
        zd_label = (
            f",zero_diff_retired={zd_nodes}({zd_spend_pct:.1f}%)"
            f",recent_zero_diff={recent_zd_nodes}/{recent_settled}"
            if zd_nodes > 0
            else ""
        )
        triggers.append(
            f"inner_process_imbalance(off_node={off_node_pct:.0f}%,"
            f"{hw_label}{zd_label},"
            f"formal_evals={formal_evals},inner_cost=${inner_cost:.2f})"
        )
    return triggers, next_zero_bucket, next_imbalance_bucket, next_det_fault, next_stalled_bucket


def _is_immediate_outer_wake_reason(reason: str) -> bool:
    """Return `True` for hard inner faults, operator steers, or zero-eval burn."""
    bare = reason.split("] ", 1)[-1] if reason.startswith("[") and "] " in reason else reason
    return bare.startswith(_IMMEDIATE_OUTER_WAKE_PREFIXES)


def _is_structural_cooldown_bypass_reason(reason: str) -> bool:
    """Return `True` for bucket/watermark-deduplicated structural imbalance or stagnation signals."""
    bare = reason.split("] ", 1)[-1] if reason.startswith("[") and "] " in reason else reason
    return bare.startswith(_STRUCTURAL_COOLDOWN_BYPASS_PREFIXES)


def filter_macro_outer_wake_reasons(
    raw_reasons: Sequence[str],
    *,
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    pre_sleep_settled: int,
    last_reviewed_kicks: Mapping[str, int],
    last_stagnation_settled_count: int,
    last_self_retire_escalation_watermark: int = 0,
    in_outer_cooldown: bool = False,
) -> tuple[list[str], int, int]:
    """Filter raw `SessionMonitor` signals down to macro Workflow-layer wave or structural inflections."""
    macro: list[str] = []
    current_kicks = read_inner_kick_counts(inner_dir)
    kick_delta_since_review = sum(
        max(0, count - int(last_reviewed_kicks.get(member, 0)))
        for member, count in current_kicks.items()
    )
    repeated_member_kick = any(
        count >= 2 and count > int(last_reviewed_kicks.get(member, 0))
        for member, count in current_kicks.items()
    )

    current_settled, effective_local_streak = read_inner_stagnation_watermarks(inner_dir)
    wave_target = workflow.default_outer_wave_events(inner_dir)
    active_hyp = workflow.checkpoint.first_lap_hypothesis
    observing_overlay = bool(active_hyp is not None or workflow.checkpoint.observing_candidate_id)
    first_lap_unsettled = bool(
        active_hyp is not None and not has_settled_node_on_active_overlay(inner_dir, active_hyp)
    )

    for reason in raw_reasons:
        bare = reason.split("] ", 1)[-1] if reason.startswith("[") and "] " in reason else reason
        if bare == "baseline_settled":
            continue
        if bare.startswith(_SESSION_MONITOR_STAGNATION_PREFIXES):
            # Route all SessionMonitor stagnation signals through the unified wave/watermark gate below.
            continue
        if bare == "inner_upstream_graduation_updated":
            if not in_outer_cooldown and not observing_overlay:
                macro.append(reason)
            continue
        if bare.startswith("inner_kick_respawn_published"):
            if (
                not first_lap_unsettled
                and not in_outer_cooldown
                and (kick_delta_since_review >= 2 or repeated_member_kick)
            ):
                macro.append(f"repeated_inner_kick_respawns(delta=+{kick_delta_since_review})")
            continue
        if bare.startswith("overlay_progress_advanced"):
            macro.append(reason)
            continue
        if bare.startswith("inner_mature_settled"):
            if not first_lap_unsettled and not observing_overlay and not in_outer_cooldown:
                macro.append(reason)
            continue
        if bare.startswith("inner_progress_advanced"):
            if not in_outer_cooldown and active_hyp is not None and not first_lap_unsettled:
                macro.append(reason)
                continue
            if (
                not first_lap_unsettled
                and not in_outer_cooldown
                and current_settled - pre_sleep_settled >= wave_target
            ):
                macro.append(reason)
            continue
        if bare == "inner_watchdog_intervention_published":
            continue
        if (
            first_lap_unsettled
            and bare != "scheduled_check_window"
            and not _is_immediate_outer_wake_reason(reason)
        ):
            continue
        if (
            in_outer_cooldown
            and bare != "scheduled_check_window"
            and not _is_immediate_outer_wake_reason(reason)
            and (observing_overlay or not _is_structural_cooldown_bypass_reason(reason))
        ):
            continue
        macro.append(reason)

    if (
        not in_outer_cooldown
        and not observing_overlay
        and read_inner_graduation_bytes(inner_dir)
        > workflow.checkpoint.last_reviewed_graduation_bytes
        and "inner_upstream_graduation_updated" not in macro
    ):
        macro.append("inner_upstream_graduation_updated")

    stagnation_wave_step = max(MIN_OUTER_WAKE_EVENTS, wave_target)
    next_stagnation_count = last_stagnation_settled_count
    next_self_retire_watermark = last_self_retire_escalation_watermark
    # Structural stagnation and self-retire streaks carry their own wave/watermark deduplication:
    # bypass routine cooldown on baseline `#0` so ongoing waste never sleeps unreviewed, while
    # protecting a newly deployed `.workflow-switch` candidate until its first post-switch node
    # settles (or the verification horizon expires).
    allow_structural_stagnation = not first_lap_unsettled and (
        (not in_outer_cooldown) or (not observing_overlay)
    )
    stagnation_due = (
        allow_structural_stagnation
        and current_settled >= last_stagnation_settled_count + stagnation_wave_step
    )
    if allow_structural_stagnation and inner_dir is not None:
        inner_slots = max(1, read_active_explorer_slot_count(inner_dir))
        if effective_local_streak == 0:
            next_self_retire_watermark = 0
        elif (
            next_self_retire_watermark == 0
            or effective_local_streak >= next_self_retire_watermark + max(2, inner_slots)
        ):
            next_self_retire_watermark = effective_local_streak
            stagnation_due = True
    if stagnation_due and (stagnation := detect_inner_frontier_or_gap_stagnation(inner_dir)):
        next_stagnation_count = current_settled
        if stagnation not in macro:
            macro.append(stagnation)
    return macro, next_stagnation_count, next_self_retire_watermark


def resolve_inner_active_workflow_info(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    inner_snap: SessionSnapshot | None = None,
) -> tuple[str, ExplorationItem | None]:
    """Resolve the active inner workflow version label and matching outer pool candidate from disk."""
    pool_items = workflow.exploration_pool.list()
    active_dir: Path | None = None
    workflow_spec = (inner_snap.workflow_spec or "").strip() if inner_snap is not None else ""
    if inner_dir is not None and inner_dir.is_dir():
        active_wf_path = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / ACTIVE_WORKFLOW_STATE_NAME
        if active_wf_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                raw_aw = json.loads(active_wf_path.read_text(encoding="utf-8"))
                if isinstance(raw_aw, Mapping):
                    active_dir = effective_active_workflow_dir(raw_aw)
        if not workflow_spec and isinstance(rec := read_workflow_session(inner_dir), Mapping):
            workflow_spec = str(rec.get("workflow_spec") or "").strip()
        if active_dir is None and workflow_spec and (spec_dir := resolve_local_workflow_spec_dir(workflow_spec)):
            active_dir = spec_dir.resolve()
    elif inner_snap is not None:
        raw_dir = (
            inner_snap.active_workflow_fallback_dir
            if inner_snap.active_workflow_status in ("rolled_back", "rejected")
            and inner_snap.active_workflow_fallback_dir
            else inner_snap.active_workflow_dir
        )
        if raw_dir and (expanded := safe_expanduser(raw_dir)) is not None:
            with suppress(OSError):
                active_dir = expanded.resolve()

    if active_dir is not None:
        for item in reversed(pool_items):
            if item.code_workspace_path:
                with suppress(OSError):
                    if Path(item.code_workspace_path).resolve() == active_dir:
                        return f"#{item.exploration_id} ({item.name}, status={item.status})", item
        return str(active_dir), None
    if baseline := next((it for it in pool_items if it.exploration_id == BASELINE_ID), None):
        return f"#{BASELINE_ID} ({(baseline.workflow_source or workflow_spec or 'baseline').strip()}, status={baseline.status})", baseline
    return workflow_spec or "unknown", None


def compute_first_lap_slot_summary(
    inner_dir: Path | None,
    hypothesis: FirstLapHypothesis | None,
) -> dict[str, object] | None:
    """Summarize active vs legacy workflow slot transition counts for an active `FirstLapHypothesis`."""
    if hypothesis is None:
        return None
    active_dir = hypothesis.switched_workflow_dir.strip()
    on_active = 0
    on_legacy = 0
    if inner_dir is not None and inner_dir.is_dir():
        switch_adopted = False
        active_wf_file = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / ACTIVE_WORKFLOW_STATE_NAME
        if active_wf_file.is_file():
            with suppress(OSError, json.JSONDecodeError):
                raw_aw = json.loads(active_wf_file.read_text(encoding="utf-8"))
                if isinstance(raw_aw, dict):
                    eff_dir = effective_active_workflow_dir(raw_aw)
                    if eff_dir is not None:
                        if not active_dir:
                            active_dir = str(eff_dir)
                            switch_adopted = True
                        elif matches_workflow_source(
                            str(eff_dir),
                            normalize_workflow_source_targets(active_dir),
                        ):
                            switch_adopted = True
        items_by_id = {}
        db_file = inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if db_file.is_file():
            with suppress(OSError, ValueError, sqlite3.Error):
                items_by_id = {
                    it.exploration_id: it
                    for it in ExplorationPool(inner_dir, read_only=True).list()
                    if it.exploration_id
                }
        active_targets = normalize_workflow_source_targets(active_dir)
        states_file = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        if states_file.is_file():
            with suppress(OSError, json.JSONDecodeError):
                raw_states = json.loads(states_file.read_text(encoding="utf-8"))
                members = raw_states.get("members") if isinstance(raw_states, dict) else None
                if isinstance(members, list):
                    for entry in members:
                        if not isinstance(entry, dict) or entry.get("role") != "Explorer":
                            continue
                        item_ids = entry.get("item_ids") or []
                        if not item_ids:
                            if switch_adopted:
                                on_active += 1
                            else:
                                on_legacy += 1
                            continue
                        item = items_by_id.get(str(item_ids[0]))
                        if item is not None and matches_workflow_source(
                            item.workflow_source,
                            active_targets,
                        ):
                            on_active += 1
                        else:
                            on_legacy += 1
    return {
        "switched_workflow_dir": active_dir,
        "target_mechanism": hypothesis.target_mechanism,
        "expected_observable_delta": hypothesis.expected_observable_delta,
        "falsification_signal": hypothesis.falsification_signal,
        "verification_horizon_sec": hypothesis.verification_horizon_sec,
        "switched_at_elapsed": hypothesis.switched_at_elapsed,
        "slots_on_active_workflow": on_active,
        "slots_pinned_to_legacy_workflow": on_legacy,
    }
