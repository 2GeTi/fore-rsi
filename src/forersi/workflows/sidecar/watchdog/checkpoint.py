# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Minimal `SidecarWatchdogCheckpoint`, intervention follow-through, and reversible invalidation log."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from forersi.agent_runtimes.usage.summary import TokenUsage, format_token_count, format_usd
from forersi.workflow_runtimes.exploration_pool import SETTLED_EXPLORATION_STATUSES
from forersi.workflow_runtimes.lead_checker_workflow import (
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    collect_richer_session_usage,
    compute_oversight_spend_breakdown,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import SessionSnapshot

WATCHDOGS_WORKGROUP_NAME = "watchdogs"
WATCHDOG_CAUSAL_RESET_FILENAME = ".watchdog-causal-reset"
DEFAULT_PATROL_INTERVAL_SECONDS = 1800
MIN_PATROL_INTERVAL_SECONDS = 60
MAX_PATROL_INTERVAL_SECONDS = 1800
MAX_BACKOFF_PATROL_INTERVAL_SECONDS = 3600
_MAX_CHECKIN_HISTORY_SAMPLES = 24
_SUBMITTED_OR_SETTLED_STATUSES = frozenset(
    {
        "queued_for_experiment",
        "experimenting",
        "pending_confirmation",
        *SETTLED_EXPLORATION_STATUSES,
    }
)

__all__ = [
    "CHECKPOINT_FILENAME",
    "DEFAULT_PATROL_INTERVAL_SECONDS",
    "MAX_BACKOFF_PATROL_INTERVAL_SECONDS",
    "MAX_PATROL_INTERVAL_SECONDS",
    "MIN_PATROL_INTERVAL_SECONDS",
    "WATCHDOGS_WORKGROUP_NAME",
    "WATCHDOG_CAUSAL_RESET_FILENAME",
    "InvalidatedNodeBackup",
    "SidecarWatchdogCheckpoint",
    "WatchdogInterventionRecord",
    "compute_adaptive_patrol_interval_seconds",
    "format_watchdog_self_telemetry",
    "normalize_watchdog_member_key",
    "reconcile_pending_interventions",
    "snapshot_activity_counts",
]


def compute_adaptive_patrol_interval_seconds(
    base_interval_seconds: int,
    *,
    consecutive_clean_patrols: int,
) -> int:
    """Apply smooth bounded backoff to `base_interval_seconds` across consecutive clean patrols."""
    base = max(MIN_PATROL_INTERVAL_SECONDS, int(base_interval_seconds))
    streak = max(0, int(consecutive_clean_patrols))
    if streak == 0:
        return base
    multiplier = min(3.0, 1.0 + 0.5 * streak)
    ceiling = max(
        float(base),
        min(
            float(MAX_BACKOFF_PATROL_INTERVAL_SECONDS),
            max(base * 3.0, float(MAX_PATROL_INTERVAL_SECONDS)),
        ),
    )
    return max(
        MIN_PATROL_INTERVAL_SECONDS,
        min(round(ceiling), round(base * multiplier)),
    )


def snapshot_activity_counts(snapshot: SessionSnapshot | None) -> tuple[int, int]:
    """Return monotonic `(settled_count, submitted_or_settled_count)` from `snapshot`."""
    if snapshot is None:
        return 0, 0
    settled = snapshot.settled_items
    submitted = sum(1 for node in snapshot.nodes if node.status in _SUBMITTED_OR_SETTLED_STATUSES)
    return settled, submitted


def normalize_watchdog_member_key(raw_key: str) -> str:
    """Strip outer whitespace, quotes, and backticks from a target member identifier."""
    cleaned = raw_key.strip()
    while len(cleaned) >= 2 and cleaned[0] in "'\"`" and cleaned[-1] == cleaned[0]:
        cleaned = cleaned[1:-1].strip()
    return cleaned.strip("'\"` \t\r\n")


class WatchdogInterventionRecord(BaseModel):
    """Lightweight baseline for one prior Watchdog action awaiting cross-turn follow-through."""

    model_config = ConfigDict(extra="ignore")

    review_number: int
    kind: str
    target: str
    summary: str
    layer: Literal["inner", "outer"] = "outer"
    baseline_step: str = ""
    baseline_tool_calls: int = 0
    baseline_turn_started_at: float | None = None


class InvalidatedNodeBackup(BaseModel):
    """Reversible pre-invalidation snapshot of one exploration node backed by firsthand evidence."""

    model_config = ConfigDict(extra="ignore")

    node_id: str
    layer: Literal["inner", "outer"] = "outer"
    review_number: int
    timestamp_utc: str
    evidence: str
    inspected_paths: list[str] = Field(default_factory=list)
    prior_status: str
    prior_measurements: list[dict[str, Any]] = Field(default_factory=list)
    prior_experiment_results: list[dict[str, Any]] = Field(default_factory=list)
    prior_experiment_result: str | None = None
    prior_analysis_summary: str | None = None
    prior_causal_notes: str = ""
    prior_experiment_summary: str | None = None
    prior_reusable_contributions: list[str] = Field(default_factory=list)
    prior_prior_stage_evaluations: list[dict[str, Any]] = Field(default_factory=list)
    prior_checker_conclusion: str | None = None
    prior_verified_workspace_fingerprint: str | None = None
    prior_branch_stop_reason: str | None = None
    prior_completed_at_seconds: float | None = None
    restored: bool = False


class WatchdogCheckinSample(BaseModel):
    """Compact telemetry sample for one completed Watchdog check-in."""

    model_config = ConfigDict(extra="ignore")

    review_number: int
    wall_epoch: float
    is_reflection: bool = False
    had_intervention: bool = False
    report_published: bool = False
    next_check_seconds: int = DEFAULT_PATROL_INTERVAL_SECONDS
    wake_reasons: list[str] = Field(default_factory=list)


class SidecarWatchdogCheckpoint(LeadCheckerCheckpoint):
    """Compact checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    watchdog_name: str | None = None
    target_session: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_auditor_name(cls, value: object) -> object:
        if isinstance(value, Mapping) and "watchdog_name" not in value and "auditor_name" in value:
            migrated = dict(value)
            migrated["watchdog_name"] = migrated.get("auditor_name")
            return migrated
        return value

    review_number: int = 0
    opening_reality_check_done: bool = False
    next_check_after_seconds: int = DEFAULT_PATROL_INTERVAL_SECONDS
    next_check_at_epoch: float | None = None
    fault_backoff_until_epoch: float | None = None
    consecutive_clean_patrols: int = 0
    last_activity_settled_count: int | None = None
    last_activity_submitted_count: int | None = None
    last_inner_activity_settled_count: int | None = None
    last_inner_activity_submitted_count: int | None = None
    last_summary: str = ""
    observed_node_ids: list[str] = Field(default_factory=list)
    pending_interventions: list[WatchdogInterventionRecord] = Field(default_factory=list)
    invalidated_nodes: dict[str, InvalidatedNodeBackup] = Field(default_factory=dict)
    reflection_count: int = 0
    last_reflection_review_number: int = 0
    checkin_history: list[WatchdogCheckinSample] = Field(default_factory=list)

    def record_checkin(
        self,
        *,
        review_number: int,
        wall_epoch: float,
        is_reflection: bool,
        had_intervention: bool,
        report_published: bool,
        next_check_seconds: int,
        wake_reasons: Sequence[str],
    ) -> None:
        """Append one bounded check-in sample and update reflection watermarks."""
        if is_reflection:
            self.reflection_count += 1
            self.last_reflection_review_number = max(
                self.last_reflection_review_number,
                review_number,
            )
        self.checkin_history.append(
            WatchdogCheckinSample(
                review_number=review_number,
                wall_epoch=wall_epoch,
                is_reflection=is_reflection,
                had_intervention=had_intervention,
                report_published=report_published,
                next_check_seconds=next_check_seconds,
                wake_reasons=list(wake_reasons)[:4],
            )
        )
        if len(self.checkin_history) > _MAX_CHECKIN_HISTORY_SAMPLES:
            self.checkin_history = self.checkin_history[-_MAX_CHECKIN_HISTORY_SAMPLES:]

    def reset_for_causal_replacement(self) -> None:
        """Clear prior observation and pending-intervention state on causal replacement."""
        self.observed_node_ids.clear()
        self.pending_interventions.clear()
        self.pending_wake_reasons.clear()
        self.fault_backoff_until_epoch = None
        self.consecutive_clean_patrols = 0
        self.last_activity_settled_count = None
        self.last_activity_submitted_count = None
        self.last_inner_activity_settled_count = None
        self.last_inner_activity_submitted_count = None


def reconcile_pending_interventions(
    records: Sequence[WatchdogInterventionRecord],
    *,
    snapshot: SessionSnapshot,
    inner_snapshot: SessionSnapshot | None = None,
) -> tuple[list[str], list[WatchdogInterventionRecord]]:
    """Check whether prior Watchdog actions landed on disk against outer and managed inner snapshots."""
    if not records:
        return [], []
    outer_members = {m.member: m for m in snapshot.members}
    inner_members = {m.member: m for m in inner_snapshot.members} if inner_snapshot else {}
    outer_nodes = {n.exploration_id: n for n in snapshot.nodes}
    inner_nodes = {n.exploration_id: n for n in inner_snapshot.nodes} if inner_snapshot else {}
    followups: list[str] = []
    still_open: list[WatchdogInterventionRecord] = []

    for rec in records:
        if rec.kind in ("message", "urgent_message", "restart"):
            member = (
                inner_members.get(rec.target)
                if rec.layer == "inner"
                else (outer_members.get(rec.target) or inner_members.get(rec.target))
            )
            if member is None:
                followups.append(
                    f"Check-in #{rec.review_number} ({rec.kind} -> {rec.target}: {rec.summary}): "
                    "seat is no longer active."
                )
                continue
            same_turn = (
                rec.kind == "message"
                and member.state == "running"
                and member.step == rec.baseline_step
                and member.turn_started_at_seconds == rec.baseline_turn_started_at
            )
            if same_turn:
                followups.append(
                    f"Check-in #{rec.review_number} queued note to {rec.target} ({rec.summary}): "
                    f"still inside prior {member.step or 'active'} turn; awaiting step boundary."
                )
                still_open.append(rec)
                continue
            delta_tools = max(0, member.tool_calls - rec.baseline_tool_calls)
            followups.append(
                f"Check-in #{rec.review_number} ({rec.kind} -> {rec.target}: {rec.summary}): "
                f"seat is now {member.state} on {member.step or 'idle'} (+{delta_tools} tool calls)."
            )
        elif rec.kind == "invalidate":
            raw_target = rec.target
            nid = raw_target.split(":", 1)[-1].lstrip("#")
            node_map = inner_nodes if rec.layer == "inner" else outer_nodes
            node = node_map.get(nid)
            status = node.status if node is not None else "missing"
            layer_tag = f"{rec.layer} " if inner_snapshot is not None else ""
            followups.append(
                f"Check-in #{rec.review_number} invalidation of {layer_tag}#{nid} "
                f"({rec.summary}): current status={status}."
            )
        else:
            followups.append(
                f"Check-in #{rec.review_number} ({rec.kind} -> {rec.target}): {rec.summary}."
            )
    return followups, still_open


def format_watchdog_self_telemetry(
    checkpoint: SidecarWatchdogCheckpoint,
    *,
    target_dir: Path,
    sidecar_dir: Path,
    inner_dir: Path | None = None,
    review_number: int,
    reflection_interval: int,
    now_epoch: float | None = None,
) -> str:
    """Render concise Watchdog spend share and patrol hit-rate for self-audit."""
    import time

    now_ts = now_epoch if now_epoch is not None else time.time()
    target_usage = collect_richer_session_usage(target_dir)
    breakdown = compute_oversight_spend_breakdown(
        target_dir,
        target_usage,
        companion_session_directory=inner_dir,
    )
    watchdog_usage = TokenUsage()
    for role_label, role_usage in breakdown.oversight_by_role:
        if "watchdog" in role_label.lower() or "auditor" in role_label.lower():
            watchdog_usage = watchdog_usage.add(role_usage)
    resolved_sidecar = sidecar_dir.resolve()
    resolved_target = target_dir.resolve()
    if (
        watchdog_usage.total_tokens == 0
        and resolved_sidecar != resolved_target
        and not resolved_sidecar.is_relative_to(resolved_target)
    ):
        watchdog_usage = collect_richer_session_usage(resolved_sidecar).total

    total_usage = breakdown.total_usage
    if total_usage.cost_usd > 0.0:
        wd_share = round(watchdog_usage.cost_usd / total_usage.cost_usd * 100.0, 1)
    elif total_usage.total_tokens > 0:
        wd_share = round(watchdog_usage.total_tokens / total_usage.total_tokens * 100.0, 1)
    else:
        wd_share = 0.0

    window_size = max(1, reflection_interval if reflection_interval > 0 else 5)
    window = checkpoint.checkin_history[-window_size:]
    interventions = sum(1 for s in window if s.had_intervention)
    reports = sum(1 for s in window if s.report_published)
    gaps = [
        window[i].wall_epoch - window[i - 1].wall_epoch
        for i in range(1, len(window))
        if window[i].wall_epoch >= window[i - 1].wall_epoch
    ]
    if window and now_ts > window[-1].wall_epoch:
        gaps.append(now_ts - window[-1].wall_epoch)
    avg_gap = f"{round(sum(gaps) / len(gaps))}s" if gaps else "first check-in"

    clean_streak_clause = (
        f", clean_streak={checkpoint.consecutive_clean_patrols}"
        if checkpoint.consecutive_clean_patrols > 0
        else ""
    )
    return (
        f"Watchdog self-audit (check-in #{review_number}): spend {format_usd(watchdog_usage.cost_usd)} "
        f"({format_token_count(watchdog_usage.total_tokens)} tok, {wd_share}% of session "
        f"{format_usd(total_usage.cost_usd)}); recent {len(window)} check-in(s): avg gap {avg_gap}, "
        f"interventions={interventions}, published reports={reports}{clean_streak_clause}."
    )
