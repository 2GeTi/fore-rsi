# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge-live` workflow for non-blocking live wiki curation and external scouting."""

from __future__ import annotations

import asyncio
import statistics
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    SETTLED_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.record_markdown import (
    resolve_item_knowledge_refs,
)
from forersi.workflow_runtimes.exploration_pool.task_state import resolve_effective_time_budget
from forersi.workflow_runtimes.knowledge.shared_docs import (
    TARGET_PROFILE_FILENAME,
    probe_network_reachability,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import compute_proportional_pacing
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    read_pool_items_safe,
    summarize_external_landmarks,
)
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from ..agents import (
    KnowledgeAgent,
    KnowledgeCheckpointBase,
    KnowledgeTurnOutcome,
    KnowledgeWorkflowBase,
    collect_primary_node_coordinates,
)
from . import COMMON_PROMPTS_DIR, PROMPTS_DIR

__all__ = [
    "DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS",
    "DEFAULT_RETIRED_ONLY_COOLDOWN_SECONDS",
    "DEFAULT_TEAM_MESSAGE_DEBOUNCE_SECONDS",
    "MIN_RETIRED_ONLY_BATCH_SIZE",
    "STAGNATION_RETIREMENT_STREAK_THRESHOLD",
    "LiveWakeEvaluation",
    "SidecarKnowledgeLiveCheckpoint",
    "SidecarKnowledgeLiveWorkflow",
    "count_positive_settled_nodes",
    "count_recent_consecutive_retirements",
    "count_settled_nodes",
    "evaluate_live_wake",
    "has_settled_baseline",
    "normalize_focus_note",
    "resolve_last_positive_settled_count",
    "resolve_live_pacing_params",
    "resolve_live_wake_reason",
]

DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS = 900.0
DEFAULT_RETIRED_ONLY_COOLDOWN_SECONDS = 1800.0
DEFAULT_TEAM_MESSAGE_DEBOUNCE_SECONDS = 120.0
MIN_RETIRED_ONLY_BATCH_SIZE = 6
STAGNATION_RETIREMENT_STREAK_THRESHOLD = 4
_POSITIVE_SETTLED_STATUSES = ("mature", "reference")
_ALL_SETTLED_STATUSES = ("mature", "reference", "retired")


class SidecarKnowledgeLiveCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    opening_pioneer_done: bool = False
    last_seen_settled_count: int = 0
    last_positive_settled_count: int | None = None
    last_turn_epoch: float = 0.0
    pending_focuses: list[str] = Field(default_factory=list)
    seen_disproved_node_ids: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LiveWakeEvaluation:
    """Computed settlement deltas and periodic wake readiness for `sidecar-knowledge-live`."""

    settled_count: int
    positive_settled_count: int
    settled_delta: int
    positive_delta: int
    recent_consecutive_retirements: int
    periodic_due: bool
    wait_interval_seconds: float | None
    is_stagnation_scouting_turn: bool
    disproof_due: bool = False
    pending_disproved_node_ids: tuple[str, ...] = ()


def normalize_focus_note(raw_focus: str | None) -> str:
    """Collapse whitespace on an explicit colleague or Watchdog focus note."""
    if not raw_focus:
        return ""
    return " ".join(str(raw_focus).strip().split())


def has_settled_baseline(items: Sequence[ExplorationItem]) -> bool:
    """Return `True` once `#0` baseline has settled, recorded experiment results, or valid/reference measurements."""
    for item in items:
        if (item.exploration_id or "").strip() == BASELINE_ID and (
            item.status in SETTLED_EXPLORATION_STATUSES
            or bool(item.experiment_results)
            or any(
                m.status in ("valid", "reference") and m.value is not None
                for m in item.measurements
            )
        ):
            return True
    return False


def _active_session_settled_items(items: Sequence[ExplorationItem]) -> list[ExplorationItem]:
    """Return non-baseline settled items produced in the active session (excluding `--reference` imports)."""
    return [
        item
        for item in items
        if (eid := (item.exploration_id or "").strip())
        and eid != BASELINE_ID
        and item.reused_from is None
        and item.status in _ALL_SETTLED_STATUSES
    ]


def _order_by_settlement_time(items: Sequence[ExplorationItem]) -> list[ExplorationItem]:
    """Order settled items chronologically by `completed_at_seconds`, preserving list order on ties or `None`."""
    return [
        item
        for _, item in sorted(
            enumerate(items),
            key=lambda pair: (
                float(pair[1].completed_at_seconds)
                if pair[1].completed_at_seconds is not None
                else -1.0,
                pair[0],
            ),
        )
    ]


def count_settled_nodes(items: Sequence[ExplorationItem]) -> int:
    """Count non-baseline settled nodes produced in the active session (excluding `--reference` imports)."""
    return len(_active_session_settled_items(items))


def count_positive_settled_nodes(items: Sequence[ExplorationItem]) -> int:
    """Count non-baseline `mature` and `reference` nodes produced in the active session."""
    return sum(
        1
        for item in _active_session_settled_items(items)
        if item.status in _POSITIVE_SETTLED_STATUSES
    )


def count_recent_consecutive_retirements(items: Sequence[ExplorationItem]) -> int:
    """Count trailing consecutive `retired` nodes at the chronological tail of active-session settlements."""
    ordered = _order_by_settlement_time(_active_session_settled_items(items))
    streak = 0
    for item in reversed(ordered):
        if item.status == "retired":
            streak += 1
        else:
            break
    return streak


def resolve_last_positive_settled_count(
    checkpoint: SidecarKnowledgeLiveCheckpoint,
    items: Sequence[ExplorationItem],
) -> tuple[int, bool]:
    """Resolve `last_positive_settled_count`, migrating legacy checkpoints cleanly on first read.

    Called by `AttachedKnowledgeLiveSidecar.maybe_curate` and
    `SidecarKnowledgeLiveWorkflow.run_lead_subflow` before evaluating wake deltas.

    Returns `(baseline_positive_count, migrated)` where `migrated` is `True` when an older
    checkpoint lacking `last_positive_settled_count` was initialized in-place so callers can
    persist it without spuriously firing on already-seen nodes.
    """
    if checkpoint.last_positive_settled_count is not None:
        return max(0, checkpoint.last_positive_settled_count), False
    if not checkpoint.opening_pioneer_done and checkpoint.last_seen_settled_count <= 0:
        return 0, False
    ordered = _order_by_settlement_time(_active_session_settled_items(items))
    seen_prefix = ordered[: max(0, checkpoint.last_seen_settled_count)]
    inferred = sum(1 for item in seen_prefix if item.status in _POSITIVE_SETTLED_STATUSES)
    checkpoint.last_positive_settled_count = inferred
    return inferred, True


def resolve_live_pacing_params(
    target_dir: Path,
    *,
    items: Sequence[ExplorationItem] = (),
    base_interval_seconds: float = DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS,
    time_budget_seconds: float | None = None,
    elapsed_seconds: float = 0.0,
    explorer_slots: int = 1,
    allow_proactive_scouting: bool = True,
) -> tuple[float, float, bool]:
    """Derive continuous proportional `(interval_seconds, retired_cooldown_seconds, proactive_allowed)`."""
    effective_budget = (
        time_budget_seconds
        if time_budget_seconds is not None
        else resolve_effective_time_budget(target_dir)
    )
    eval_durations = [
        float(it.experiment_duration_seconds)
        for it in items
        if it.experiment_duration_seconds is not None and it.experiment_duration_seconds > 0
    ]
    eval_p50 = float(statistics.median(eval_durations)) if eval_durations else None
    total_tokens = 0
    knowledge_share = 0.0
    with suppress(OSError, ValueError):
        from forersi.workflow_runtimes.monitoring.budget_pacing import (
            collect_richer_session_usage,
            compute_oversight_spend_breakdown,
        )

        usage_snap = collect_richer_session_usage(target_dir)
        breakdown = compute_oversight_spend_breakdown(target_dir, usage_snap)
        total_tokens = breakdown.total_usage.total_tokens
        knowledge_share = breakdown.knowledge_share_pct / 100.0
    pacing = compute_proportional_pacing(
        time_budget_seconds=effective_budget,
        elapsed_seconds=elapsed_seconds,
        total_tokens=total_tokens,
        knowledge_share=knowledge_share,
        eval_duration_p50_seconds=eval_p50,
        explorer_slots=max(1, int(explorer_slots)),
        configured_watchdog_default=int(max(60.0, base_interval_seconds)),
    )
    kb_dilation = max(1.0, float(pacing.knowledge_overhead_dilation))
    if effective_budget is None:
        eff_interval = max(60.0, float(base_interval_seconds)) * kb_dilation
        eff_retired_cooldown = max(
            eff_interval, DEFAULT_RETIRED_ONLY_COOLDOWN_SECONDS * kb_dilation
        )
    else:
        eff_interval = (
            max(
                120.0,
                min(float(base_interval_seconds), float(pacing.watchdog_fallback_seconds)),
            )
            * kb_dilation
        )
        eff_retired_cooldown = max(
            eff_interval,
            min(DEFAULT_RETIRED_ONLY_COOLDOWN_SECONDS * kb_dilation, eff_interval * 2.0),
        )
    proactive_allowed = bool(allow_proactive_scouting and pacing.proactive_knowledge_scout_allowed)
    return eff_interval, eff_retired_cooldown, proactive_allowed


def evaluate_live_wake(
    items: Sequence[ExplorationItem],
    *,
    last_seen_settled_count: int,
    last_positive_settled_count: int,
    last_turn_epoch: float,
    opening_pioneer_done: bool,
    interval_seconds: float = DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS,
    retired_cooldown_seconds: float | None = None,
    kb_interval: int | None = None,
    require_interval_for_positive_when_unbounded: bool = True,
    allow_proactive_scouting: bool = True,
    now: float | None = None,
    seen_disproved_node_ids: Sequence[str] | None = None,
) -> LiveWakeEvaluation:
    """Compute positive vs retired-only wake readiness and stagnation-scouting state.

    Called by both `AttachedKnowledgeLiveSidecar.maybe_curate` and standalone
    `SidecarKnowledgeLiveWorkflow.run_lead_subflow` so attached and standalone modes share one
    cadence policy:
      - Positive progress (`mature` / `reference`): wake on `positive_delta >= kb_interval` when
        a positive batch threshold `kb_interval > 0` is configured, or once `interval_seconds`
        elapses (batching unbounded single settlements when `kb_interval is None` instead of
        waking on every individual node).
      - Retired-only progress (`positive_delta == 0` and `settled_delta > 0`): require both a
        meaningful batch (`>= max(6, kb_interval or 6)`) and cooldown (`>= retired_cooldown_seconds`).
    """
    settled_ordered = _order_by_settlement_time(_active_session_settled_items(items))
    if seen_disproved_node_ids is not None:
        seen_disproved_set = {nid.strip() for nid in seen_disproved_node_ids if nid and nid.strip()}
        disproof_candidates = [
            item
            for item in settled_ordered
            if (eid := (item.exploration_id or "").strip()) and eid not in seen_disproved_set
        ]
    else:
        disproof_candidates = settled_ordered[max(0, last_seen_settled_count) :]
    pending_disproved_node_ids = tuple(
        eid
        for item in disproof_candidates
        if (eid := (item.exploration_id or "").strip())
        and any(is_disproved for _, is_disproved in resolve_item_knowledge_refs(item))
    )
    disproof_due = bool(pending_disproved_node_ids)
    settled_count = len(settled_ordered)
    positive_settled_count = sum(
        1 for item in settled_ordered if item.status in _POSITIVE_SETTLED_STATUSES
    )
    settled_delta = max(0, settled_count - max(0, last_seen_settled_count))
    positive_delta = max(0, positive_settled_count - max(0, last_positive_settled_count))
    retired_delta = max(0, settled_delta - positive_delta)
    recent_retirements = count_recent_consecutive_retirements(items)

    periodic_enabled = kb_interval is None or kb_interval > 0
    current_epoch = time.time() if now is None else now
    elapsed = max(0.0, current_epoch - last_turn_epoch)
    retired_batch_threshold = max(
        MIN_RETIRED_ONLY_BATCH_SIZE,
        kb_interval
        if (kb_interval is not None and kb_interval > 0)
        else MIN_RETIRED_ONLY_BATCH_SIZE,
    )
    eff_retired_cooldown = max(
        float(interval_seconds),
        float(
            retired_cooldown_seconds
            if retired_cooldown_seconds is not None
            else DEFAULT_RETIRED_ONLY_COOLDOWN_SECONDS
        ),
    )

    is_stagnation_scouting_turn = (
        allow_proactive_scouting
        and opening_pioneer_done
        and positive_delta == 0
        and retired_delta >= STAGNATION_RETIREMENT_STREAK_THRESHOLD
    )

    periodic_due = False
    wait_interval_seconds: float | None = None
    if periodic_enabled and disproof_due:
        periodic_due = True
    elif periodic_enabled and opening_pioneer_done:
        if positive_delta > 0:
            interval_elapsed = elapsed >= interval_seconds
            if kb_interval is not None and kb_interval > 0:
                positive_ready = positive_delta >= kb_interval
            else:
                positive_ready = not require_interval_for_positive_when_unbounded
            periodic_due = positive_ready or interval_elapsed
            if not periodic_due:
                wait_interval_seconds = float(interval_seconds)
        elif settled_delta > 0:
            effective_batch_threshold = (
                min(retired_batch_threshold, STAGNATION_RETIREMENT_STREAK_THRESHOLD)
                if is_stagnation_scouting_turn
                else retired_batch_threshold
            )
            batch_ready = (
                max(recent_retirements, settled_delta) >= effective_batch_threshold
                if is_stagnation_scouting_turn
                else settled_delta >= effective_batch_threshold
            )
            cooldown_elapsed = elapsed >= (
                float(interval_seconds) if is_stagnation_scouting_turn else eff_retired_cooldown
            )
            periodic_due = batch_ready and cooldown_elapsed
            if batch_ready and not cooldown_elapsed:
                wait_interval_seconds = (
                    float(interval_seconds) if is_stagnation_scouting_turn else eff_retired_cooldown
                )

    return LiveWakeEvaluation(
        settled_count=settled_count,
        positive_settled_count=positive_settled_count,
        settled_delta=settled_delta,
        positive_delta=positive_delta,
        recent_consecutive_retirements=recent_retirements,
        periodic_due=periodic_due,
        wait_interval_seconds=wait_interval_seconds,
        is_stagnation_scouting_turn=is_stagnation_scouting_turn,
        disproof_due=disproof_due,
        pending_disproved_node_ids=pending_disproved_node_ids,
    )


def resolve_live_wake_reason(
    *,
    has_message: bool,
    resumed_draft_due: bool,
    opening_due: bool,
    is_stagnation_scouting_turn: bool,
    disproof_due: bool = False,
    closeout_due: bool = False,
    explicit_flush: bool = False,
) -> str:
    """Resolve the canonical wake reason label shared by attached and standalone live loops."""
    if disproof_due:
        return "disproved_knowledge_card"
    if has_message:
        return "teammate_or_watchdog_message"
    if resumed_draft_due:
        return "resumed_unfinished_draft"
    if opening_due:
        return "opening_pioneer_after_baseline"
    if closeout_due:
        return "closeout_flush"
    if explicit_flush:
        return "explicit_flush"
    if is_stagnation_scouting_turn:
        return "stagnation_scouting"
    return "periodic_curation"


class SidecarKnowledgeLiveWorkflow(
    KnowledgeWorkflowBase[SidecarKnowledgeLiveCheckpoint, KnowledgeAgent]
):
    """Curate `<session>/knowledge/` asynchronously as the sole writer with private-draft atomic publish.

    Non-blocking lifecycle:
        `#0` baseline produces results --> async opening pioneer turn (1-3 high-leverage cards)
            --> rest at 0 tokens until gentle periodic timer (with new progress) or direct
                teammate/`Watchdog`/`Coordinator` message
            --> inspect primary workspaces/`artifacts/`/transcripts/`cache/` first, scout external
                blind spots, send 1-line tips to relevant explorers when warranted, edit private
                `draft/` workspace (merge/rewrite/retire first), atomically publish & clear shadows
            --> unified 2-compaction 55% lossless rotation via `rotate_lead_if_needed`
    """

    workflow_name = "sidecar-knowledge-live"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, COMMON_PROMPTS_DIR)
    checkpoint_cls = SidecarKnowledgeLiveCheckpoint
    session_concluded_reason = "Live knowledge curation concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.active_workspace_id = ""
        self.attached_ready = asyncio.Event()
        self.attached_close_event = asyncio.Event()
        self.on_operator_interrupt: Callable[[], None] | None = None

    def notify_operator_interrupt(self) -> None:
        """Wake standalone polling or forward attached messages/steers to `AttachedKnowledgeLiveSidecar`."""
        super().notify_operator_interrupt()
        if self.on_operator_interrupt is not None:
            self.on_operator_interrupt()

    def enqueue_focus(self, focus: str) -> bool:
        """Persist an explicit colleague or Watchdog focus note if not already queued."""
        cleaned = normalize_focus_note(focus)
        if not cleaned:
            return False
        if cleaned not in self.checkpoint.pending_focuses:
            self.checkpoint.pending_focuses.append(cleaned)
            self.save_checkpoint()
        return True

    def classify_pending_live_messages(
        self,
        *,
        debounce_seconds: float = DEFAULT_TEAM_MESSAGE_DEBOUNCE_SECONDS,
        now: float | None = None,
    ) -> tuple[bool, float | None]:
        """Return `(message_ready, wait_interval_seconds)` coalescing rapid routine teammate replies.

        Watchdog/Coordinator steers, explicit focus notes, and messages arriving after
        `debounce_seconds` of quiet wake immediately. Routine teammate messages arriving right
        after a turn wait up to `debounce_seconds` so bursts of replies coalesce into one turn.
        """
        has_urgent = bool(
            self.checkpoint.pending_feedback or self.checkpoint.pending_focuses
        ) or any(
            reason != "team_message_received" for reason in self.checkpoint.pending_wake_reasons
        )
        if has_urgent:
            return True, None
        if not self.has_pending_lead_wakeup():
            return False, None
        if self.checkpoint.last_turn_epoch <= 0.0 or debounce_seconds <= 0.0:
            return True, None
        current_epoch = time.time() if now is None else now
        delta = current_epoch - self.checkpoint.last_turn_epoch
        if delta < 0.0 or delta >= debounce_seconds:
            return True, None
        return False, float(debounce_seconds)

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Serve attached parent wakes, or monitor a `--reference` session standalone."""
        self.active_workspace_id = workspace_id
        if self.attached_parent is not None:
            self.attached_ready.set()
            await self.wait_for_first_signal(
                self.attached_close_event.wait(),
                self.stop_requested.wait(),
                self.task.wait_for_stop(),
            )
            return

        target_dir = self.resolve_target_session_dir()
        db_file = target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        ran_after_stop = False
        while (
            not self.shutting_down
            and not self.stop_requested.is_set()
            and not self.task.should_stop
        ):
            self.operator_interrupt.clear()
            rec = WorkflowRunner.read_workflow_session(target_dir)
            target_live = isinstance(rec, dict) and rec.get("state") == WorkflowState.RUNNING.value
            items: list[ExplorationItem] = []
            if db_file.is_file():
                items = await asyncio.to_thread(
                    lambda: ExplorationPool(target_dir, read_only=True).list()
                )
            baseline_positive, migrated = resolve_last_positive_settled_count(
                self.checkpoint,
                items,
            )
            if migrated:
                self.save_checkpoint()
            eff_interval, eff_retired_cooldown, eff_proactive = await asyncio.to_thread(
                resolve_live_pacing_params,
                target_dir,
                items=items,
                base_interval_seconds=DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS,
                elapsed_seconds=self.task.elapsed_seconds,
                allow_proactive_scouting=target_live,
            )
            wake_eval = evaluate_live_wake(
                items,
                last_seen_settled_count=self.checkpoint.last_seen_settled_count,
                last_positive_settled_count=baseline_positive,
                last_turn_epoch=self.checkpoint.last_turn_epoch,
                opening_pioneer_done=self.checkpoint.opening_pioneer_done,
                interval_seconds=eff_interval,
                retired_cooldown_seconds=eff_retired_cooldown,
                kb_interval=None,
                require_interval_for_positive_when_unbounded=True,
                allow_proactive_scouting=eff_proactive,
                seen_disproved_node_ids=self.checkpoint.seen_disproved_node_ids,
            )
            baseline_settled = has_settled_baseline(items)
            has_message, _ = self.classify_pending_live_messages(
                debounce_seconds=min(DEFAULT_TEAM_MESSAGE_DEBOUNCE_SECONDS, eff_interval)
                if target_live
                else 0.0,
            )
            opening_due = not self.checkpoint.opening_pioneer_done and (
                baseline_settled or not target_live
            )
            periodic_due = (
                wake_eval.periodic_due
                if target_live
                else (self.checkpoint.opening_pioneer_done and wake_eval.settled_delta > 0)
            )
            resumed_draft_due = self.has_unfinished_draft()
            if (
                has_message
                or resumed_draft_due
                or wake_eval.disproof_due
                or opening_due
                or periodic_due
            ):
                wake_reason = resolve_live_wake_reason(
                    has_message=has_message,
                    resumed_draft_due=resumed_draft_due,
                    disproof_due=wake_eval.disproof_due,
                    opening_due=opening_due,
                    is_stagnation_scouting_turn=wake_eval.is_stagnation_scouting_turn,
                )
                await self.curate_live_turn(
                    workspace_id,
                    wake_reason=wake_reason,
                    focuses=tuple(self.checkpoint.pending_focuses),
                    settled_count=wake_eval.settled_count,
                    positive_settled_count=wake_eval.positive_settled_count,
                    is_stagnation_scouting_turn=wake_eval.is_stagnation_scouting_turn,
                    baseline_settled=baseline_settled,
                    disproved_node_ids=wake_eval.pending_disproved_node_ids,
                )
                if not target_live:
                    ran_after_stop = True
                    return
                continue
            if not target_live:
                if ran_after_stop or self.checkpoint.curation_turn_number > 0:
                    return
                await self.curate_live_turn(
                    workspace_id,
                    wake_reason="standalone_reference_pass",
                    focuses=tuple(self.checkpoint.pending_focuses),
                    settled_count=wake_eval.settled_count,
                    positive_settled_count=wake_eval.positive_settled_count,
                    is_stagnation_scouting_turn=False,
                    baseline_settled=baseline_settled,
                )
                return
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.wait_for_first_signal(
                        self.operator_interrupt.wait(),
                        self.stop_requested.wait(),
                        self.task.wait_for_stop(),
                    ),
                    timeout=min(30.0, DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS),
                )

    async def curate_live_turn(
        self,
        workspace_id: str,
        *,
        wake_reason: str = "periodic_curation",
        focuses: Sequence[str] = (),
        settled_count: int = 0,
        positive_settled_count: int = 0,
        is_stagnation_scouting_turn: bool = False,
        network_reachability: str | None = None,
        baseline_settled: bool | None = None,
        disproved_node_ids: Sequence[str] = (),
    ) -> KnowledgeTurnOutcome:
        """Execute one live `knowledge-1` turn inside the private draft workspace and publish atomically."""
        target_session = self.resolve_target_session_dir()
        baseline_ready = (
            baseline_settled
            if baseline_settled is not None
            else await asyncio.to_thread(
                lambda: has_settled_baseline(read_pool_items_safe(target_session))
            )
        )
        clean_net = (network_reachability or "").strip()
        net_state = clean_net or await asyncio.to_thread(probe_network_reachability)
        effective_owner = self.attached_parent or self
        lit_dir = effective_owner.research_literature_dir.resolve()
        repos_dir = effective_owner.research_repos_dir.resolve()
        primary_lines, record_lines = await asyncio.to_thread(
            collect_primary_node_coordinates,
            target_session,
        )
        external_landmark_lines, has_unbeaten_external_landmarks = await asyncio.to_thread(
            summarize_external_landmarks,
            target_session,
        )
        teammates = self.active_teammate_names()
        clean_focuses = [foc for raw in focuses if (foc := normalize_focus_note(raw))]

        agent = await self.ensure_lead_member(workspace_id)
        if await self.rotate_lead_if_needed(agent):
            agent = await self.ensure_lead_member(workspace_id)
        consumed_wake_reasons = set(self.checkpoint.pending_wake_reasons)
        prev_positive = self.checkpoint.last_positive_settled_count or 0

        register_lines = [
            f"- Wake reason: `{wake_reason}`",
            (
                f"- Settled empirical nodes seen: `{settled_count}` "
                f"(previous turn: `{self.checkpoint.last_seen_settled_count}`; "
                f"positive mature/reference: `{positive_settled_count}`, previous: `{prev_positive}`)"
            ),
            f"- Raw transcripts directory: `{(target_session / 'runtime' / 'harnesses').resolve()}`",
        ]
        if clean_focuses:
            register_lines.append("- Focus notes: " + " | ".join(clean_focuses))

        outcome = await self.execute_knowledge_turn(
            agent,
            template_name="knowledge/curate_batch.j2",
            prompt_context={
                "wake_reason": wake_reason,
                "is_opening_pioneer": wake_reason == "opening_pioneer_after_baseline",
                "is_stagnation_scouting_turn": is_stagnation_scouting_turn,
                "focus_notes": clean_focuses,
                "network_reachability": net_state,
                "literature_cache_dir": lit_dir.resolve(),
                "repos_cache_dir": repos_dir.resolve(),
                "transcripts_dir": (target_session / "runtime" / "harnesses").resolve(),
                "primary_node_lines": primary_lines,
                "record_claim_lines": record_lines,
                "external_landmark_lines": list(external_landmark_lines),
                "has_unbeaten_external_landmarks": has_unbeaten_external_landmarks,
                "active_teammates": teammates,
                "target_profile_exists": resolve_session_brief_path(
                    target_session, TARGET_PROFILE_FILENAME
                ).is_file(),
            },
            register_lines=tuple(register_lines),
        )

        async with self._steering_lock:
            self.checkpoint.pending_wake_reasons = [
                r for r in self.checkpoint.pending_wake_reasons if r not in consumed_wake_reasons
            ]
            # Keep wakeup armed if a teammate/Watchdog message arrived in inbox mid-turn.
            if (
                self.has_pending_lead_wakeup(agent)
                and "team_message_received" not in self.checkpoint.pending_wake_reasons
            ):
                lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
                if agent.inbox or (lead_group is not None and lead_group.saved_inboxes):
                    self.checkpoint.pending_wake_reasons.append("team_message_received")
            if baseline_ready:
                self.checkpoint.opening_pioneer_done = True
            if wake_reason == "disproved_knowledge_card" and disproved_node_ids:
                for nid in disproved_node_ids:
                    cleaned_nid = nid.strip()
                    if cleaned_nid and cleaned_nid not in self.checkpoint.seen_disproved_node_ids:
                        self.checkpoint.seen_disproved_node_ids.append(cleaned_nid)
            self.checkpoint.last_seen_settled_count = max(
                self.checkpoint.last_seen_settled_count,
                settled_count,
            )
            self.checkpoint.last_positive_settled_count = max(
                self.checkpoint.last_positive_settled_count or 0,
                positive_settled_count,
            )
            self.checkpoint.last_turn_epoch = time.time()
            if clean_focuses:
                consumed = set(clean_focuses)
                self.checkpoint.pending_focuses = [
                    foc
                    for foc in self.checkpoint.pending_focuses
                    if normalize_focus_note(foc) not in consumed
                ]
            self.save_checkpoint()

        await self.rotate_lead_if_needed(agent)
        return outcome
