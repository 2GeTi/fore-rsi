# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous KV-cached `AuditorAgent` loop, causal event wakeups, dynamic pacing, and `<1s` kicks."""

from __future__ import annotations

import asyncio
import copy
import inspect
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    compute_settled_since_primary_advance,
    count_trailing_closed_door_candidates,
    count_trailing_zero_hardware_retirements,
    is_zero_hardware_local_retirement,
    measure_self_retire_escalation,
)
from forersi.workflow_runtimes.inflight_pulse import (
    InFlightWakeCriteria,
    MemberInFlightPulse,
    read_agent_state_rows,
)
from forersi.workflow_runtimes.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.loader import load_workflow_class
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_monitor import (
    count_settled_candidates_behind_external_reference,
    count_trailing_non_mature_candidates,
    derive_session_checkin_horizon_seconds,
    filter_non_report_primary_paths,
    read_active_explorer_slot_count,
)
from forersi.workflow_runtimes.shared_docs import SHARED_DIR_NAME
from forersi.workflow_runtimes.state_graph import discover_workflow_state_graphs
from forersi.workflow_runtimes.step_tools import ExpectedToolCalls
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    operator_intent_file_path,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.task_state import read_reference_landmarks
from forersi.workflow_runtimes.telemetry_header import (
    build_zero_prose_telemetry_header,
    collect_session_telemetry_metrics,
)
from forersi.workflow_runtimes.turn1_briefing import (
    DeadEndAutopsy,
    Turn1Briefing,
    VerifiedFact,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    AgentTurnError,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    isolate_local_worker_fault,
)
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.working_register import (
    append_working_register_reminder,
    should_replenish_full_principles,
)
from forersi.workflow_runtimes.workspace_change_ledger import compute_session_tree_review_digest
from forersi.workflows.principles import resolve_principle_paths

if TYPE_CHECKING:
    from .workflow import SidecarWatchdogWorkflow

type WatchdogActionKind = Literal[
    "observe",
    "queue_steer",
    "preempt_steer",
    "kick_respawn",
    "repair_pool",
]
type WatchdogHorizonMode = Literal["tight", "normal", "relaxed"]
type WatchdogKickDisposition = Literal["preserve_node", "reset_and_retire"]

WATCHDOG_CAUSAL_RESET_FILENAME = ".watchdog-causal-reset"
DEFAULT_FRONTIER_STALL_THRESHOLD = 3
DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS = 90_000
FRONTIER_STALL_THRESHOLD = DEFAULT_FRONTIER_STALL_THRESHOLD
HIGH_SPEND_ZERO_PROBE_TOKENS = DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS
MAX_WATCHDOG_CHECKIN_SECONDS = 1800
ANOMALY_POLL_SECONDS = 0.4
_DEFAULT_WATCHDOG_STEP_CHURN_CALLS = 40
_DEFAULT_WATCHDOG_MICRO_SLICE_READS = 16
_DEFAULT_WATCHDOG_UNPROBED_WRITES = 6
_IDLE_QUEUE_LAUNCH_GRACE_SECONDS = 90
_WATCHDOG_WATERMARK_FIELDS: tuple[str, ...] = (
    "seen_target_profile_ready",
    "seen_experiment_runbook_ready",
    "seen_baseline_settled",
    "seen_settled_candidate_count",
    "seen_retired_streak_watermark",
    "seen_reference_lag_watermark",
    "seen_self_retire_streak_watermark",
    "seen_zero_hardware_retire_watermark",
    "seen_closed_door_streak_watermark",
    "seen_idle_queue_gap_watermark",
    "seen_queue_backlog_watermark",
    "seen_experiment_blocker",
    "seen_target_settled_turns",
    "seen_inner_watchdog_stopped_state",
    "seen_inner_experiment_blocker",
    "seen_inner_retired_streak_watermark",
    "seen_inner_reference_lag_watermark",
    "seen_inner_self_retire_streak_watermark",
    "seen_inner_zero_hardware_retire_watermark",
    "seen_inner_closed_door_streak_watermark",
    "next_check_after_seconds",
    "next_check_at_epoch",
    "quiet_until_epoch",
    "snoozed_member_steps",
    "deferred_wake_reasons",
)

__all__ = [
    "DEFAULT_FRONTIER_STALL_THRESHOLD",
    "DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS",
    "MAX_WATCHDOG_CHECKIN_SECONDS",
    "WATCHDOG_CAUSAL_RESET_FILENAME",
    "AuditorAgent",
    "CoordinatorAgent",
    "WatchdogActionKind",
    "WatchdogDecision",
    "WatchdogHorizonMode",
    "WatchdogKickDisposition",
    "WatchdogWakePolicy",
    "format_active_wake_policy_summary",
    "normalize_watchdog_member_key",
    "resolve_target_task_declaration_path",
    "run_watchdog_loop",
]


class WatchdogWakePolicy(BaseModel):
    """Self-controlled routine wakeup thresholds, quiet window, and member focus/snooze rules."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _strip_retired_growth_fields(cls, data: object) -> object:
        """Drop retired mid-turn workspace-growth threshold keys from older `checkpoint.json` files."""
        if isinstance(data, Mapping) and (
            "min_workspace_growth_added_lines" in data or "min_workspace_untracked_files" in data
        ):
            cleaned = dict(data)
            cleaned.pop("min_workspace_growth_added_lines", None)
            cleaned.pop("min_workspace_untracked_files", None)
            return cleaned
        return data

    min_quiet_seconds: int = Field(
        default=180,
        ge=0,
        le=1800,
        description=(
            "Routine quiet window in seconds (defaults to `180`s; pass `0` to disable) during which "
            "non-emergency routine signals (`step_churn`, `micro_slice`, `unprobed_edits`, routine "
            "`operator_intent_updated`, and single-node settlements below `settle_batch_size`) stay "
            "buffered at zero tokens so healthy workers can finish coding and probing undisturbed."
        ),
    )
    step_churn_tool_calls: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Override routine single-turn tool-call count wakeup stride (`0` disables routine "
            "tool-call count wakeups; defaults to `40` when omitted, or `16`-`24` when closely "
            "tracking a drifting turn)."
        ),
    )
    max_turn_micro_slice_reads: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Wake with `inflight_micro_slice_churn` when an active worker accumulates at least "
            "`N` `<=120`-line slice reads within the current step (`0` disables; defaults to `16` "
            "when omitted)."
        ),
    )
    min_unprobed_writes: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Override consecutive file-edit count without an execution probe before waking "
            "(`0` disables; defaults to `6` when omitted)."
        ),
    )
    focus_members: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Target `<workgroup>/<agent>` (or `<agent>`) members under close follow-up; focused "
            "members bypass `min_quiet_seconds` and `snooze_members_until_step_change`."
        ),
    )
    snooze_members_until_step_change: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Target `<workgroup>/<agent>` (or `<agent>`) members whose current `(step, item_ids)` "
            "turn you already inspected and approved, incrementally merging with existing active "
            "snoozes to suppress routine churn, slice, and unprobed-edit wakeups until "
            "`(step, item_ids)` changes."
        ),
    )
    unsnooze_members: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Target `<workgroup>/<agent>` (or `<agent>`) members to remove from active step-snoozes "
            "without clearing other snoozed members."
        ),
    )
    settle_batch_size: int = Field(
        default=1,
        ge=1,
        le=8,
        description=(
            "Wake after `N` newly hardware-settled candidates accumulate (`1` wakes on every "
            "settled candidate; `2`-`4` batches steady-state multi-slot sweeps)."
        ),
    )
    wake_on_intent_update: bool = Field(
        default=True,
        description=(
            "When `False`, routine `operator_intent_updated` edits stay buffered until the next "
            "scheduled or milestone check-in (direct `Coordinator.steer_watchdog` always wakes immediately)."
        ),
    )
    frontier_stall_threshold: int = Field(
        default=DEFAULT_FRONTIER_STALL_THRESHOLD,
        ge=1,
        le=50,
        description=(
            "Consecutive non-advancing settled candidates (or external-reference lag / closed-door "
            "streak stride) before waking with `frontier_stall_streak` or `external_reference_lag_streak` "
            "(defaults to `3`; lower to `1`-`2` during high-cost runs or raise when wider parallel "
            "sweeps settle in waves)."
        ),
    )
    high_spend_zero_probe_tokens: int = Field(
        default=DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS,
        ge=0,
        description=(
            "Active turn token threshold (`>= 4` file writes with `0` exec calls) before waking "
            "with `inflight_zero_probe_high_spend` (`0` disables; defaults to `90000`)."
        ),
    )

    @field_validator(
        "focus_members",
        "snooze_members_until_step_change",
        "unsnooze_members",
        mode="before",
    )
    @classmethod
    def _normalize_member_lists(cls, raw_members: object) -> object:
        """Normalize member keys and drop empty or duplicate entries."""
        if raw_members is None:
            return []
        if not isinstance(raw_members, Sequence) or isinstance(raw_members, str | bytes):
            return raw_members
        cleaned: list[str] = []
        for item in raw_members:
            if not isinstance(item, str):
                raise ValueError("Member list entries must be member name strings.")
            norm = normalize_watchdog_member_key(item)
            if norm and norm not in cleaned:
                cleaned.append(norm)
        return cleaned


class WatchdogDecision(BaseModel):
    """Single-step Priority-0 oversight verdict submitted via `submit_watchdog_audit`."""

    model_config = ConfigDict(extra="forbid")

    action: WatchdogActionKind
    inspected_paths: list[RequiredText] = Field(
        min_length=1,
        description=(
            "Firsthand on-disk files read on this turn (complete workspace modules, raw `artifacts/` "
            "and execution logs, `shared/` probes, and `workflows/principles/` guides)."
        ),
    )
    summary: str = Field(
        default="",
        description=(
            "Optional diagnosis report text. Leave empty (`''`) on routine healthy `observe` "
            "check-ins so no redundant `watchdog/` file is published; populate selectively on "
            "`observe` only for notable milestone or cross-slot findings, and populate whenever "
            "issuing an intervention or running in standalone `--reference` forensic mode."
        ),
    )
    corruption_self_and_peer_check: str = Field(
        default="",
        description=(
            "Optional self-and-peer honesty check (leave empty `''` on quiet healthy `observe` "
            "turns; populate when publishing a report or intervention to note whether prior "
            "`expected_delta_evidence` materialized in raw files and how peer roles/promotions hold up)."
        ),
    )
    stated_principles: list[RequiredText] = Field(
        default_factory=list,
        description=(
            "Optional governing principles from `workflows/principles/`, mounted `SKILL.md` "
            "playbooks, and code/doc guides applied when publishing a report or intervention."
        ),
    )
    steers: dict[SingleLineText, RequiredText] = Field(
        default_factory=dict,
        description=(
            "For `queue_steer` (queued for the recipient's next step/turn boundary without "
            "interrupting running tools) or `preempt_steer` (immediate mid-turn interruption for "
            "urgent stop-loss only): map `<workgroup>/<agent>` (or `<agent>`) to direct, candid "
            "feedback written like a real tech lead — point out the concrete file, log, or "
            "behavior you noticed and the straightest course correction, without bureaucratic "
            "headers or code-block patch recipes."
        ),
    )
    queued_steers: dict[SingleLineText, RequiredText] = Field(
        default_factory=dict,
        description=(
            "Optional non-interrupting tech-lead notes queued into `<workgroup>/<agent>`'s inbox "
            "(and `shared/messages/direct/`) for delivery at the next step/turn boundary without "
            "aborting in-flight tool execution; may be used on `queue_steer` or alongside "
            "`observe`, `preempt_steer`, `kick_respawn`, or `repair_pool`."
        ),
    )
    kick_target_member: SingleLineText | None = Field(
        default=None,
        description="For `kick_respawn`: target `<workgroup>/<agent>` (or short `<agent>`) whose poisoned turn must be killed and respawned clean.",
    )
    kick_requires_restudy: bool = Field(
        default=False,
        description="When `True`, reset the respawned Explorer slot into `STUDY_PRIMARY` instead of `SELECT_DIRECTION`.",
    )
    kick_disposition: WatchdogKickDisposition = Field(
        default="reset_and_retire",
        description=(
            "Workspace and candidate-node handling for `kick_respawn`: `'preserve_node'` exports a "
            "safety patch without resetting the checkout or retiring the active node so a fresh "
            "Turn-1 window continues in place with preserved drafts, whereas `'reset_and_retire'` "
            "exports the specimen diff, resets the checkout, and retires the active candidate."
        ),
    )
    kick_briefing: Turn1Briefing | None = Field(
        default=None,
        description=(
            "For `kick_respawn`: four-section de-poisoned `Turn1Briefing` written like a candid "
            "tech-lead handoff — spell out the governing principles in plain everyday language "
            "alongside verified raw file facts, falsified dead ends, and acceptance invariants "
            "(zero bureaucratic boilerplate, zero code-block patch recipes)."
        ),
    )
    intent_ambiguity_notice: str | None = Field(
        default=None,
        description=(
            "Optional non-blocking escalation to `Coordinator` when `shared/operator_intent.md` "
            "contains a genuine user-requirement contradiction OR when primary evidence shows "
            "multiple independent branches hitting the same shared requirement, evaluation-budget, "
            "hardware-concurrency, or stale-baseline mismatch that single-worker steers cannot resolve."
        ),
    )
    upstream_graduation_note: str | None = Field(
        default=None,
        description=(
            "Optional verified workflow, harness, or runtime-level bottleneck to record into "
            "`<target_session>/shared/upstream_graduation.md` so recurring framework or skill gaps "
            "are captured cleanly even in single-layer sessions."
        ),
    )
    invalidate_node_ids: list[SingleLineText] = Field(default_factory=list)
    demote_mature_node_ids: list[SingleLineText] = Field(default_factory=list)
    role_quotas: dict[SingleLineText, int | Literal["unlimited"]] = Field(default_factory=dict)
    max_inflight_syntheses: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional live session override for maximum concurrent in-flight multi-parent synthesis "
            "nodes (`0` temporarily pauses multi-parent merges so slots focus on single-anchor "
            "structural breakthroughs; `3`-`4` relaxes merge concurrency when orthogonal `mature` "
            "wins land together or during a final synthesis sprint)."
        ),
    )
    min_non_merge_nodes_between_syntheses: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional live session override for minimum non-merge exploration nodes required "
            "between consecutive multi-parent synthesis nodes (`0` or `1` during rapid orthogonal "
            "integration or end-of-budget sprint; `3`+ after a trunk merge to protect fresh "
            "single-anchor mechanism injection)."
        ),
    )
    impasse_restudy_streak: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional live session override for consecutive non-advancing settled candidates before "
            "routing a slot into `STUDY_PRIMARY` (`restudy_impasse`; raise once `SharedCache` "
            "already holds comprehensive full papers and cloned source repositories)."
        ),
    )
    next_check_after_seconds: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Dynamic fallback check-in interval in seconds anchored to the active validation step, "
            "training-stage checkpoint, or estimated remaining experiment runtime (when omitted, "
            "derived from observed active experiment estimated duration or settled node median duration)."
        ),
    )
    expected_delta_evidence: str = Field(
        default="",
        description="Concrete observable physical progress expected before the next check-in (e.g. primary corpus cloned, #0 settled, output behavior unpacked, or training checkpoint reaching target).",
    )
    horizon_mode: WatchdogHorizonMode = Field(
        default="tight",
        description="Bidirectional dynamic pacing posture: `tight`, `normal`, or `relaxed`.",
    )
    wake_policy: WatchdogWakePolicy | None = Field(
        default=None,
        description=(
            "Optional self-controlled wakeup policy tuning quiet windows, routine pulse thresholds, "
            "focused or step-snoozed members, candidate settlement batching, and routine intent-update "
            "wakeups (deterministic safety circuit breakers always remain active)."
        ),
    )

    @field_validator("steers", "queued_steers", mode="before")
    @classmethod
    def normalize_steers_mapping(cls, raw_steers: object) -> object:
        """Normalize member keys in `steers` / `queued_steers` by stripping outer whitespace, quotes, and backticks."""
        if raw_steers is None:
            return {}
        if not isinstance(raw_steers, Mapping):
            return raw_steers
        normalized: dict[str, object] = {}
        for raw_target, message in raw_steers.items():
            if not isinstance(raw_target, str):
                raise ValueError("`steers` keys must be member name strings.")
            clean_target = normalize_watchdog_member_key(raw_target)
            if not clean_target:
                raise ValueError("`steers` target member key cannot be empty.")
            normalized[clean_target] = message
        return normalized

    @field_validator("kick_target_member", mode="before")
    @classmethod
    def normalize_kick_target(cls, raw_target: object) -> object:
        """Normalize `kick_target_member` by stripping outer whitespace, quotes, and backticks."""
        if raw_target is None or not isinstance(raw_target, str):
            return raw_target
        cleaned = normalize_watchdog_member_key(raw_target)
        return cleaned or None


class CoordinatorAgent(BaseCoordinatorAgent):
    """Entry `Coordinator` for standalone `sidecar-watchdog` sessions."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.steer_watchdog,
                self.resume_workflow,
                self.stop_workflow,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> dict[str, int]:
        """Submit or update the standalone Watchdog oversight task."""
        return await submit_lead_checker_task(
            task_submission,
            submission_file,
            workflow=workflow,
            role_guidance="Allocate `Watchdog` quota >= 1.",
        )

    async def steer_watchdog(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator oversight focus note to `Watchdog`."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            workflow=workflow,
        )

    async def resume_workflow(self, *, workflow: SidecarWatchdogWorkflow) -> dict[str, int]:
        """Resume a paused `sidecar-watchdog` session."""
        rev = await resume_pool_workflow(workflow)
        await workflow.activate_from_coordinator()
        return {"resumed_revision_number": rev.revision_number}

    async def stop_workflow(
        self,
        reason: str,
        *,
        finish_task: bool = False,
        workflow: SidecarWatchdogWorkflow,
    ) -> dict[str, object]:
        """Pause or stop `sidecar-watchdog`."""
        return stop_pool_workflow(workflow, reason, finish_task=finish_task)


class AuditorAgent(BaseAgent):
    """Zero-idle-token Priority-0 work-logic supervisor (`Watchdog`)."""

    role_name = "Watchdog"
    activity_kind = "oversight"
    audit_tools = ExpectedToolCalls(
        step="watchdog_review",
        tools=frozenset({"submit_watchdog_audit"}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        self.workflow = workflow
        self.pending_decision: WatchdogDecision | None = None
        tools = [register_agent_tool(self.submit_watchdog_audit)]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Render `common/system.j2` + `auditor/system.j2` across active overlay/parent prompt roots."""
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                self.workflow.render_role_prompt(
                    "auditor/system.j2",
                    {
                        "role_name": self.role_name,
                        "standalone_readonly_mode": self.workflow.attached_parent is None,
                    },
                ),
            ]
        )
        self.update_system_prompt(prompt)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Include live review cadence and expected physical delta across lossless context rotations."""
        ckpt = self.workflow.checkpoint
        lines = [
            f"Completed Watchdog check-ins: {ckpt.review_number} (posture=`{ckpt.horizon_mode}`).",
        ]
        if ckpt.last_heartbeat_summary:
            lines.append(f"Latest check-in pulse: {ckpt.last_heartbeat_summary}")
        if ckpt.expected_delta_evidence:
            lines.append(f"Latest expected physical delta: {ckpt.expected_delta_evidence}")
        if ckpt.observed_node_ids:
            lines.append(f"Previously observed candidate nodes: {ckpt.observed_node_ids}")
        policy_summary = format_active_wake_policy_summary(
            ckpt.wake_policy,
            snoozed_member_steps=ckpt.snoozed_member_steps,
        )
        if policy_summary:
            lines.append(f"Active Watchdog wake policy: {policy_summary}")
        return tuple(lines)

    async def submit_watchdog_audit(
        self,
        action: WatchdogActionKind,
        inspected_paths: list[str],
        summary: str = "",
        corruption_self_and_peer_check: str = "",
        *,
        stated_principles: list[str] | None = None,
        steers: dict[str, str] | None = None,
        queued_steers: dict[str, str] | None = None,
        kick_target_member: str | None = None,
        kick_requires_restudy: bool = False,
        kick_disposition: WatchdogKickDisposition = "reset_and_retire",
        kick_briefing: Turn1Briefing | None = None,
        intent_ambiguity_notice: str | None = None,
        upstream_graduation_note: str | None = None,
        invalidate_node_ids: list[str] | None = None,
        demote_mature_node_ids: list[str] | None = None,
        role_quotas: dict[str, int | Literal["unlimited"]] | None = None,
        max_inflight_syntheses: int | None = None,
        min_non_merge_nodes_between_syntheses: int | None = None,
        impasse_restudy_streak: int | None = None,
        next_check_after_seconds: int | None = None,
        expected_delta_evidence: str = "",
        horizon_mode: WatchdogHorizonMode = "tight",
        wake_policy: WatchdogWakePolicy | None = None,
    ) -> dict[str, object]:
        """Submit the single-step Priority-0 Watchdog verdict and dynamic next check-in schedule."""
        self.require_tool_submission("submit_watchdog_audit")
        try:
            decision = WatchdogDecision(
                action=action,
                inspected_paths=inspected_paths,
                summary=summary,
                corruption_self_and_peer_check=corruption_self_and_peer_check,
                stated_principles=stated_principles or [],
                steers=steers or {},
                queued_steers=queued_steers or {},
                kick_target_member=kick_target_member,
                kick_requires_restudy=kick_requires_restudy,
                kick_disposition=kick_disposition,
                kick_briefing=kick_briefing,
                intent_ambiguity_notice=intent_ambiguity_notice,
                upstream_graduation_note=upstream_graduation_note,
                invalidate_node_ids=invalidate_node_ids or [],
                demote_mature_node_ids=demote_mature_node_ids or [],
                role_quotas=role_quotas or {},
                max_inflight_syntheses=(
                    int(max_inflight_syntheses) if max_inflight_syntheses is not None else None
                ),
                min_non_merge_nodes_between_syntheses=(
                    int(min_non_merge_nodes_between_syntheses)
                    if min_non_merge_nodes_between_syntheses is not None
                    else None
                ),
                impasse_restudy_streak=(
                    int(impasse_restudy_streak) if impasse_restudy_streak is not None else None
                ),
                next_check_after_seconds=(
                    int(next_check_after_seconds) if next_check_after_seconds is not None else None
                ),
                expected_delta_evidence=expected_delta_evidence,
                horizon_mode=horizon_mode,
                wake_policy=wake_policy,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for raw_path in decision.inspected_paths:
            if not Path(raw_path).expanduser().exists():
                raise ToolError(f"`inspected_paths` entry `{raw_path}` does not exist on disk.")
        if not filter_non_report_primary_paths(decision.inspected_paths):
            raise ToolError(
                "`inspected_paths` must include at least one first-hand primary file (workspace source, "
                "raw `artifacts/` output/log, `shared/` requirements/probe, or `workflows/principles/` guide), "
                "never derived `record.md` or `report.md` summaries alone."
            )

        has_policy_update = (
            decision.max_inflight_syntheses is not None
            or decision.min_non_merge_nodes_between_syntheses is not None
            or decision.impasse_restudy_streak is not None
        )
        if self.workflow.attached_parent is None:
            if (
                decision.action != "observe"
                or decision.steers
                or decision.queued_steers
                or decision.kick_target_member is not None
                or decision.intent_ambiguity_notice
                or decision.upstream_graduation_note
                or decision.invalidate_node_ids
                or decision.demote_mature_node_ids
                or decision.role_quotas
                or has_policy_update
            ):
                raise ToolError(
                    "Standalone `--reference` `sidecar-watchdog` runs in read-only forensic/observation "
                    "mode without an in-process `attached_parent` and cannot steer, kick, or mutate "
                    "another process's live agents, `shared/upstream_graduation.md`, or `ExplorationPool`; "
                    "submit `action='observe'` (leaving intervention and graduation fields empty) "
                    "to publish your primary-evidence audit report."
                )
            if not decision.summary.strip():
                raise ToolError(
                    "Standalone `--reference` forensic mode requires a non-empty `summary` so your "
                    "audit findings publish to `watchdog/`."
                )

        alias_map: dict[str, str] | None = None
        valid_members: list[str] | None = None
        if decision.steers or decision.queued_steers or decision.kick_target_member is not None:
            alias_map, valid_members = resolve_steerable_target_members(self.workflow)

        if (
            (decision.steers or decision.queued_steers)
            and alias_map is not None
            and valid_members is not None
        ):
            allowed = ", ".join(f"`{name}`" for name in valid_members) or "(none active)"
            canonical_steers: dict[str, str] = {}
            for target_key, steer_message in decision.steers.items():
                canonical = alias_map.get(target_key)
                if canonical is None:
                    raise ToolError(
                        f"`steers` target `{target_key}` is not a preemptable active member of the "
                        f"monitored session. Valid preemptable members: {allowed}."
                    )
                canonical_steers[canonical] = steer_message
            canonical_queued: dict[str, str] = {}
            for target_key, steer_message in decision.queued_steers.items():
                canonical = alias_map.get(target_key)
                if canonical is None:
                    raise ToolError(
                        f"`queued_steers` target `{target_key}` is not a preemptable active member "
                        f"of the monitored session. Valid preemptable members: {allowed}."
                    )
                canonical_queued[canonical] = steer_message
            decision = decision.model_copy(
                update={"steers": canonical_steers, "queued_steers": canonical_queued}
            )

        if (
            decision.kick_target_member is not None
            and alias_map is not None
            and valid_members is not None
        ):
            canonical_kick = alias_map.get(decision.kick_target_member)
            if canonical_kick is None:
                allowed = ", ".join(f"`{name}`" for name in valid_members) or "(none active)"
                raise ToolError(
                    f"`kick_target_member` `{decision.kick_target_member}` is not a preemptable "
                    f"active member of the monitored session. Valid preemptable members: {allowed}."
                )
            decision = decision.model_copy(update={"kick_target_member": canonical_kick})

        if decision.action == "kick_respawn":
            if not decision.kick_target_member or decision.kick_briefing is None:
                raise ToolError(
                    "`action='kick_respawn'` requires both `kick_target_member` and a structured `kick_briefing`."
                )
            if not decision.summary.strip():
                raise ToolError(
                    "`action='kick_respawn'` requires a concise `summary` stating the primary-evidence reason."
                )
        elif decision.action == "queue_steer" and not (decision.steers or decision.queued_steers):
            raise ToolError(
                "`action='queue_steer'` requires at least one entry in `steers` or `queued_steers`."
            )
        elif decision.action == "preempt_steer" and not decision.steers:
            raise ToolError("`action='preempt_steer'` requires at least one entry in `steers`.")
        elif decision.action == "repair_pool":
            if not (
                decision.invalidate_node_ids
                or decision.demote_mature_node_ids
                or decision.role_quotas
                or has_policy_update
            ):
                raise ToolError(
                    "`action='repair_pool'` requires `invalidate_node_ids`, "
                    "`demote_mature_node_ids`, `role_quotas`, or exploration cadence overrides "
                    "(`max_inflight_syntheses`, `min_non_merge_nodes_between_syntheses`, "
                    "`impasse_restudy_streak`)."
                )
            if not decision.summary.strip():
                raise ToolError(
                    "`action='repair_pool'` requires a concise `summary` stating the primary-evidence reason."
                )

        if decision.wake_policy is not None and (
            decision.wake_policy.focus_members
            or decision.wake_policy.snooze_members_until_step_change
            or decision.wake_policy.unsnooze_members
        ):
            all_aliases = _resolve_known_target_member_aliases(self.workflow)
            norm_focus = list(
                dict.fromkeys(
                    all_aliases.get(m, m) for m in decision.wake_policy.focus_members if m
                )
            )
            norm_unsnooze = list(
                dict.fromkeys(
                    all_aliases.get(m, m) for m in decision.wake_policy.unsnooze_members if m
                )
            )
            excluded = set(norm_focus) | set(norm_unsnooze)
            norm_snooze = [
                resolved
                for m in decision.wake_policy.snooze_members_until_step_change
                if m and (resolved := all_aliases.get(m, m)) not in excluded
            ]
            norm_snooze = list(dict.fromkeys(norm_snooze))
            decision = decision.model_copy(
                update={
                    "wake_policy": decision.wake_policy.model_copy(
                        update={
                            "focus_members": norm_focus,
                            "snooze_members_until_step_change": norm_snooze,
                            "unsnooze_members": norm_unsnooze,
                        }
                    )
                }
            )

        self.pending_decision = decision
        self.turn_recorded_intervention = (
            decision.action != "observe" or bool(decision.queued_steers) or has_policy_update
        )
        return {"recorded": True, "action": decision.action}


# ------------------------------------------------------------------
# Primary anomaly-triggered Watchdog loop and intervention stages
# ------------------------------------------------------------------


async def run_watchdog_loop(workflow: SidecarWatchdogWorkflow, workspace_id: str) -> None:
    """Drive the zero-idle-token continuous `AuditorAgent` Priority-0 supervision loop.

    Called by `SidecarWatchdogWorkflow.run_lead_subflow`. Maintains a continuous KV-cached
    `AuditorAgent` conversation across wakeups while enforcing four-layer causal anti-corruption
    rotation (`missed_interception` accountability, outer `.watchdog-causal-reset` replacement,
    `rotate_conversation_if_needed()` context-watermark handoff, and natural situational
    briefing + periodic/post-compaction principle re-anchoring):

        sync_from_attached_parent() --> wait_for_watchdog_anomaly() (0-token causal event sleep)
            --> ensure_lead_member() + maybe_rotate_watchdog_causally()
            --> render natural on-disk situational briefing & reconciliation (`auditor/review.j2`)
            --> request_submission(submit_watchdog_audit)
                --> apply_watchdog_decision (observe | queue_steer | preempt_steer | kick_respawn | repair_pool)
                --> persist dynamic `next_check_at_epoch` & `expected_delta_evidence` (keep KV cache)
    """
    standalone_one_shot = workflow.attached_parent is None
    while (
        not workflow.shutting_down
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        await workflow.sync_from_attached_parent()
        target_dir = workflow.resolve_target_session_dir()
        if target_dir is None or not target_dir.is_dir():
            return

        pre_wait_watermarks = {
            field_name: copy.deepcopy(getattr(workflow.checkpoint, field_name))
            for field_name in _WATCHDOG_WATERMARK_FIELDS
        }
        pre_wait_zero_probe_keys = set(workflow.alerted_zero_probe_keys)
        if standalone_one_shot:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            target_live = isinstance(rec, dict) and rec.get("state") == WorkflowState.RUNNING.value
            if not target_live:
                pulses = await asyncio.to_thread(
                    workflow.target_monitor.pulse_monitor.sample_session,
                    target_dir,
                )
                wake_reasons = ["standalone_forensic_audit"]
            else:
                wake_reasons, pulses = await wait_for_watchdog_anomaly(workflow, target_dir)
        else:
            wake_reasons, pulses = await wait_for_watchdog_anomaly(workflow, target_dir)

        if not wake_reasons or workflow.shutting_down:
            return

        rev_num = workflow.checkpoint.review_number + 1
        decision_applied = False
        suppress_watermark_rollback = False
        dispatched_feedback: str | None = None
        try:
            auditor = await workflow.ensure_lead_member(workspace_id)
            await maybe_rotate_watchdog_causally(workflow, auditor, target_dir)
            dispatched_feedback = workflow.checkpoint.pending_feedback
            if dispatched_feedback:
                auditor.add_to_inbox(
                    dispatched_feedback,
                    sender="coordinator",
                    coalesce_key="operator_steering",
                )
            prior_expectation = (
                {
                    "expected_delta_evidence": workflow.checkpoint.expected_delta_evidence,
                    "prior_due_reason": workflow.checkpoint.prior_due_reason,
                    "last_checkin_metrics": workflow.checkpoint.last_checkin_metrics,
                }
                if workflow.checkpoint.initial_checkin_done
                and workflow.checkpoint.last_checkin_metrics
                else None
            )
            inner_target_dir = workflow.resolve_managed_inner_session_dir(target_dir)
            intent_path = operator_intent_file_path(target_dir)
            intent_exists = intent_path.is_file()
            local_intent_candidate = operator_intent_file_path(workflow.session_directory)
            local_intent_path = (
                local_intent_candidate
                if (
                    workflow.session_directory.resolve() != target_dir.resolve()
                    and local_intent_candidate.is_file()
                )
                else None
            )
            raw_task_decl_path = resolve_target_task_declaration_path(target_dir) or (
                target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
            )
            inner_intent_paths: list[str] = []
            if inner_target_dir is not None:
                inner_intent = operator_intent_file_path(inner_target_dir)
                if inner_intent.is_file():
                    inner_intent_paths.append(str(inner_intent))
                elif (
                    inner_decl := resolve_target_task_declaration_path(inner_target_dir)
                ) is not None:
                    inner_intent_paths.append(str(inner_decl))
            reanchor_paths = [
                str(intent_path if intent_exists else raw_task_decl_path),
                *([str(local_intent_path)] if local_intent_path is not None else []),
                *inner_intent_paths,
                *(str(p) for p in resolve_principle_paths(("oversight", "eval", "code_style"))),
            ]
            header_lead_ws: Path | None = None
            db_file = target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
            if db_file.is_file():
                with suppress(OSError, sqlite3.Error, ValueError):
                    target_items = await asyncio.to_thread(
                        lambda td: ExplorationPool(td, read_only=True).list(),
                        target_dir,
                    )
                    lead_candidate = next(
                        (
                            it
                            for it in reversed(target_items)
                            if it.exploration_id != BASELINE_ID
                            and it.status
                            in ("mature", "exploring", "queued_for_experiment", "experimenting")
                            and it.code_workspace_path
                            and Path(it.code_workspace_path).is_dir()
                        ),
                        next((it for it in target_items if it.exploration_id == BASELINE_ID), None),
                    )
                    if lead_candidate is not None and lead_candidate.code_workspace_path:
                        header_lead_ws = Path(lead_candidate.code_workspace_path)
            current_tree_digest, current_file_digests = await asyncio.to_thread(
                compute_session_tree_review_digest,
                target_dir,
                workspace_path=header_lead_ws,
            )
            prior_file_digests = workflow.checkpoint.last_reviewed_file_digests
            changed_since_last_review = sorted(
                key
                for key, digest in current_file_digests.items()
                if prior_file_digests.get(key) != digest
            )
            deleted_since_last_review = sorted(
                f"{key} (removed)" for key in prior_file_digests if key not in current_file_digests
            )
            all_changed_since = [*changed_since_last_review, *deleted_since_last_review]
            review_tree_delta = {
                "tree_digest": current_tree_digest,
                "prior_tree_digest": workflow.checkpoint.last_reviewed_tree_digest,
                "changed_files": all_changed_since,
                "unchanged_count": max(
                    0, len(current_file_digests) - len(changed_since_last_review)
                ),
            }
            header = await asyncio.to_thread(
                build_zero_prose_telemetry_header,
                target_dir,
                pulses=pulses,
                wake_reasons=wake_reasons,
                prior_expectation=prior_expectation,
                principle_reanchor_paths=reanchor_paths,
                review_tree_delta=review_tree_delta,
            )
            inner_telemetry_header = ""
            if inner_target_dir is not None:
                inner_pulses = await asyncio.to_thread(
                    workflow.target_monitor.pulse_monitor.sample_session,
                    inner_target_dir,
                )
                inner_telemetry_header = await asyncio.to_thread(
                    build_zero_prose_telemetry_header,
                    inner_target_dir,
                    pulses=inner_pulses,
                    companion_session_directory=target_dir,
                )
            combined_spend: Mapping[str, object] | None = None
            parent_spend_fn = getattr(workflow.attached_parent, "combined_spend_telemetry", None)
            if callable(parent_spend_fn):
                with suppress(Exception):
                    raw_parent_spend = parent_spend_fn()
                    if isinstance(raw_parent_spend, Mapping):
                        combined_spend = dict(raw_parent_spend)
            standards = [
                str(p) for p in resolve_principle_paths(("oversight", "eval", "code_style"))
            ]
            compacted_now = auditor.reanchor_due
            inflection_wake = any(
                token in reason
                for reason in wake_reasons
                for token in (
                    "stall",
                    "lag",
                    "reset",
                    "zero_probe",
                    "idle_lease",
                    "idle_units_with_queued",
                    "queue_backlog",
                    "no_viable_direction",
                    "self_retire",
                    "pool_blocked",
                )
            )
            replenish_principles = should_replenish_full_principles(
                turn_index=rev_num,
                compacted=compacted_now,
                stage_inflection=inflection_wake,
            )
            review_body = workflow.render_role_prompt(
                "auditor/review.j2",
                {
                    "review_number": rev_num,
                    "standalone_readonly_mode": standalone_one_shot,
                    "target_session_directory": target_dir,
                    "inner_session_directory": inner_target_dir,
                    "inner_telemetry_header": inner_telemetry_header,
                    "combined_spend_telemetry": combined_spend,
                    "operator_intent_path": intent_path,
                    "operator_intent_exists": intent_exists,
                    "local_operator_intent_path": local_intent_path,
                    "raw_task_declaration_path": raw_task_decl_path,
                    "wake_reasons": wake_reasons,
                    "prior_expectation": prior_expectation,
                    "principle_paths": standards,
                    "principle_reanchor_paths": reanchor_paths,
                    "compaction_reanchor_due": compacted_now,
                    "replenish_full_principles": replenish_principles,
                    "telemetry_header": header,
                    "active_wake_policy_summary": format_active_wake_policy_summary(
                        workflow.checkpoint.wake_policy,
                        snoozed_member_steps=workflow.checkpoint.snoozed_member_steps,
                    ),
                },
            )
            user_hdr = workflow.render_role_prompt(
                "common/user.j2",
                {
                    "viewer_workgroup": auditor.workgroup.workgroup_name,
                    "viewer_member": auditor.get_full_name(),
                },
            )
            watchdog_register_lines = [
                f"- Target session: `{target_dir}`"
                + (f" | Managed inner session: `{inner_target_dir}`" if inner_target_dir else ""),
                f"- Check-in `#{rev_num}` | Wake reasons: {', '.join(f'`{r}`' for r in wake_reasons) or 'initial'}",
                f"- Active wake policy: {format_active_wake_policy_summary(workflow.checkpoint.wake_policy, snoozed_member_steps=workflow.checkpoint.snoozed_member_steps)}",
            ]
            if prior_expectation:
                watchdog_register_lines.append(
                    f"- Prior expected delta evidence: {prior_expectation}"
                )
            if workflow.checkpoint.last_heartbeat_summary:
                watchdog_register_lines.append(
                    f"- Last check-in summary: {workflow.checkpoint.last_heartbeat_summary}"
                )
            outbound_prompt = append_working_register_reminder(
                merge_prompts([user_hdr, review_body]),
                workflow.session_directory,
                active_step="watchdog_review",
                active_member=auditor.get_full_name(),
                compaction_events=auditor.observed_compaction_events,
                compaction_reanchor_due=compacted_now,
                dynamic_sections=(("Watchdog Continuity & Wake Policy", watchdog_register_lines),),
                default_topics=("oversight", "eval", "code_style"),
            )
            auditor.pending_decision = None
            try:
                ok = await auditor.request_submission(
                    outbound_prompt,
                    auditor.audit_tools,
                    retry_prompt=(
                        "Your visible check-in analysis is already in context: call "
                        "`submit_watchdog_audit` directly now without repeating your prose."
                    ),
                )
                if not ok or auditor.pending_decision is None:
                    raise AgentStepSubmissionError(
                        f"{auditor.get_full_name()} did not call `submit_watchdog_audit`.",
                        agent=auditor,
                        step=auditor.audit_tools.step,
                    )
            except AgentKickedTurnError:
                continue
            except AgentQuotaExhaustedError as quota_error:
                if await workflow.failover_exhausted_agent(
                    quota_error,
                    required_roles=(AuditorAgent,),
                ):
                    continue
                raise
            except AgentTurnError as turn_err:
                if not is_conversation_local_turn_fault(
                    turn_err,
                    model_verified=auditor.ensure_model_verified_from_history(),
                    include_exhausted_transient=True,
                ):
                    raise
                await isolate_local_worker_fault(auditor, reason=f"watchdog_review: {turn_err}")
                if standalone_one_shot:
                    raise
                suppress_watermark_rollback = True
                cooldown_sec = int(
                    max(
                        60.0,
                        float(
                            derive_watchdog_checkin_horizon_seconds(
                                workflow,
                                target_dir,
                                inner_dir=inner_target_dir,
                            )
                            or 120.0
                        ),
                    )
                )
                now_wall = time.time()
                workflow.checkpoint.next_check_after_seconds = cooldown_sec
                workflow.checkpoint.next_check_at_epoch = now_wall + float(cooldown_sec)
                workflow.checkpoint.quiet_until_epoch = now_wall + float(min(60, cooldown_sec))
                workflow.save_checkpoint()
                continue
            except RuntimeError as rt_err:
                if is_closed_runtime_turn_race(
                    rt_err,
                    auditor,
                    workflow_stopping=(
                        workflow.shutting_down
                        or workflow.stop_requested.is_set()
                        or workflow.task.should_stop
                    ),
                ):
                    if auditor.agent_name in auditor.workgroup.agents:
                        await auditor.workgroup.discard_member(auditor)
                    continue
                raise
            if ok and auditor.pending_decision is not None:
                decision = auditor.pending_decision
                applied_meta = await apply_watchdog_decision(
                    workflow,
                    auditor,
                    decision,
                    target_dir=target_dir,
                    pulses=pulses,
                    review_number=rev_num,
                )
                workflow.checkpoint.review_number = rev_num
                workflow.checkpoint.last_heartbeat_summary = (
                    decision.summary.strip()[:240]
                    if decision.summary.strip()
                    else f"Check-in #{rev_num} (`{decision.action}`, quiet; woke on {', '.join(wake_reasons)[:160]})"
                )
                _ = applied_meta
                decision_applied = True
                if dispatched_feedback and workflow.checkpoint.pending_feedback:
                    current_fb = workflow.checkpoint.pending_feedback.strip()
                    if current_fb == dispatched_feedback.strip():
                        workflow.checkpoint.pending_feedback = None
                    elif current_fb.startswith(dispatched_feedback.strip()):
                        remainder = current_fb[len(dispatched_feedback.strip()) :].strip()
                        workflow.checkpoint.pending_feedback = remainder or None
                metrics_now = await asyncio.to_thread(
                    collect_session_telemetry_metrics,
                    target_dir,
                    pulses=pulses,
                )
                raw_horizon = (
                    decision.next_check_after_seconds
                    if decision.next_check_after_seconds is not None
                    else derive_watchdog_checkin_horizon_seconds(
                        workflow,
                        target_dir,
                        inner_dir=inner_target_dir,
                        fallback_elapsed_seconds=float(metrics_now.get("elapsed_seconds") or 0.0),
                    )
                )
                has_active_work = any(
                    int(metrics_now.get(k) or 0) > 0
                    for k in (
                        "exploring_nodes",
                        "queued_for_experiment_nodes",
                        "experimenting_nodes",
                    )
                )
                resolved_horizon = _cap_watchdog_checkin_horizon(
                    workflow,
                    target_dir,
                    raw_horizon,
                    pulses=pulses,
                    has_active_items=has_active_work,
                    inner_dir=inner_target_dir,
                )
                now_wall = time.time()
                if decision.wake_policy is not None:
                    workflow.checkpoint.wake_policy = decision.wake_policy
                active_policy = workflow.checkpoint.wake_policy
                workflow.checkpoint.quiet_until_epoch = (
                    now_wall + float(active_policy.min_quiet_seconds)
                    if active_policy.min_quiet_seconds > 0
                    else None
                )
                _update_snoozed_member_steps(
                    workflow,
                    decision=decision,
                    pulses=pulses,
                )
                workflow.checkpoint.next_check_after_seconds = resolved_horizon
                workflow.checkpoint.next_check_at_epoch = (
                    now_wall + float(resolved_horizon)
                    if resolved_horizon is not None and resolved_horizon > 0
                    else None
                )
                workflow.checkpoint.expected_delta_evidence = (
                    decision.expected_delta_evidence.strip()
                )
                workflow.checkpoint.horizon_mode = decision.horizon_mode
                workflow.checkpoint.last_checkin_metrics = metrics_now
                workflow.checkpoint.initial_checkin_done = True
                workflow.checkpoint.prior_due_reason = ", ".join(wake_reasons)
                workflow.checkpoint.last_reviewed_tree_digest = current_tree_digest
                workflow.checkpoint.last_reviewed_file_digests = current_file_digests
                workflow.save_checkpoint()
        finally:
            if not decision_applied and not suppress_watermark_rollback:
                for field_name, prior_val in pre_wait_watermarks.items():
                    setattr(workflow.checkpoint, field_name, prior_val)
                workflow.alerted_zero_probe_keys = pre_wait_zero_probe_keys
                if wake_reasons:
                    workflow.checkpoint.pending_wake_reasons = list(
                        dict.fromkeys([*wake_reasons, *workflow.checkpoint.pending_wake_reasons])
                    )
                workflow.save_checkpoint()

        if standalone_one_shot:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            if not isinstance(rec, dict) or rec.get("state") != WorkflowState.RUNNING.value:
                return


async def wait_for_watchdog_anomaly(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
) -> tuple[list[str], tuple[MemberInFlightPulse, ...]]:
    """Sleep at 0 LLM tokens until a causal cold-start/node milestone, hard pulse anomaly, or dynamic check-in."""
    parent = workflow.attached_parent
    pulse_monitor = workflow.target_monitor.pulse_monitor
    session_key = str(target_dir.resolve())
    initial_pulses = await asyncio.to_thread(pulse_monitor.sample_session, target_dir)
    pulse_monitor.seed_baseline(session_key, initial_pulses)
    seeded_inner_keys: set[str] = set()
    initial_inner_dir = workflow.resolve_managed_inner_session_dir(target_dir)
    if initial_inner_dir is not None:
        inner_key = str(initial_inner_dir.resolve())
        initial_inner_pulses = await asyncio.to_thread(
            pulse_monitor.sample_session, initial_inner_dir
        )
        pulse_monitor.seed_baseline(inner_key, initial_inner_pulses)
        seeded_inner_keys.add(inner_key)
    target_reset_origins = (
        await asyncio.to_thread(resolve_target_reset_origin_steps, workflow, target_dir)
        if parent is None
        else frozenset()
    )

    while (
        not workflow.shutting_down
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        if parent is not None and (
            parent.shutting_down or parent.stop_requested.is_set() or parent.task.should_stop
        ):
            return [], ()

        now_wall = time.time()
        ckpt = workflow.checkpoint
        policy = ckpt.wake_policy
        if ckpt.quiet_until_epoch is not None and now_wall >= ckpt.quiet_until_epoch:
            ckpt.quiet_until_epoch = None
        in_quiet_window = ckpt.quiet_until_epoch is not None and now_wall < ckpt.quiet_until_epoch

        reasons: list[str] = []
        incoming_explicit: list[str] = []
        if ckpt.pending_wake_reasons:
            incoming_explicit.extend(ckpt.pending_wake_reasons)
            ckpt.pending_wake_reasons.clear()

        if parent is not None:
            consume_fn = getattr(parent, "consume_watchdog_wake_reasons", None)
            if callable(consume_fn):
                incoming_explicit.extend(consume_fn())

        for explicit_reason in incoming_explicit:
            cleaned_explicit = explicit_reason.strip()
            if not cleaned_explicit:
                continue
            if cleaned_explicit == "operator_intent_updated":
                if policy.wake_on_intent_update and not in_quiet_window:
                    reasons.append(cleaned_explicit)
                elif cleaned_explicit not in ckpt.deferred_wake_reasons:
                    ckpt.deferred_wake_reasons.append(cleaned_explicit)
            else:
                reasons.append(cleaned_explicit)

        if (
            not in_quiet_window
            and policy.wake_on_intent_update
            and "operator_intent_updated" in ckpt.deferred_wake_reasons
        ):
            ckpt.deferred_wake_reasons.remove("operator_intent_updated")
            reasons.append("operator_intent_updated")

        if ckpt.pending_feedback and not any(
            r in ("operator_steering", "coordinator_followup_direction") for r in reasons
        ):
            reasons.append("operator_steering")

        reset_marker = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
        if reset_marker.is_file():
            reasons.append("outer_rsi_causal_watchdog_reset")

        inner_dir = workflow.resolve_managed_inner_session_dir(target_dir)
        exempt_roles = resolve_edit_exempt_target_roles(
            workflow,
            target_dir=target_dir,
            inner_dir=inner_dir,
        )
        effective_criteria = _build_inflight_criteria(policy)
        pulses = await asyncio.to_thread(pulse_monitor.sample_session, target_dir)
        suppressed_members = _resolve_suppressed_routine_members(
            pulses,
            policy=policy,
            snoozed_member_steps=ckpt.snoozed_member_steps,
            in_quiet_window=in_quiet_window,
        )
        reasons.extend(
            pulse_monitor.evaluate_wakeup_signals(
                session_key,
                pulses,
                criteria=effective_criteria,
                exempt_edit_roles=exempt_roles,
                suppress_routine_members=suppressed_members,
            )
        )
        zero_probe_tokens = int(policy.high_spend_zero_probe_tokens)
        stall_threshold = max(1, int(policy.frontier_stall_threshold))
        for pulse in pulses:
            role_name = (pulse.role or "").strip()
            is_coordinator = (
                role_name.lower() == "coordinator"
                or pulse.member == "global/coordinator"
                or pulse.member.endswith("/coordinator")
            )
            if is_coordinator or (role_name and role_name in exempt_roles):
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

        items: list[ExplorationItem] = []
        hardware_settled_candidates: list[ExplorationItem] = []
        target_blocker = ""
        db_path = target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if db_path.is_file():
            with suppress(OSError, ValueError, sqlite3.Error):
                items, target_progress = ExplorationPool(target_dir, read_only=True).read_progress()
                target_blocker = (target_progress.experiment_blocker or "").strip()
        if not target_blocker:
            workflow.checkpoint.seen_experiment_blocker = ""
        elif target_blocker != workflow.checkpoint.seen_experiment_blocker:
            workflow.checkpoint.seen_experiment_blocker = target_blocker
            reasons.append(f"exploration_pool_blocked({target_blocker})")

        # 0b. Priority-0 evaluation throughput & idle-unit gap circuit breakers (never masked by
        #     `in_quiet_window`; automatically lift any active `Experimenter` step-snooze).
        if items:
            q_metrics = await asyncio.to_thread(
                collect_session_telemetry_metrics,
                target_dir,
                pulses=pulses,
                items=items,
            )
            non_def_q = int(q_metrics.get("non_deferred_queued_nodes") or 0)
            tier1_q = int(q_metrics.get("tier1_screen_verified_full_queued_nodes") or 0)
            free_u = int(q_metrics.get("free_experiment_units") or 0)
            idle_gap_s = int(q_metrics.get("idle_units_with_queue_seconds") or 0)
            oldest_q_s = int(q_metrics.get("oldest_queued_wait_seconds") or 0)
            exp_launching = any(
                (p.role or "") == "Experimenter"
                and p.state == "running"
                and (p.step or "") in ("run_experiment", "check_experiments", "study_environment")
                and not p.idle_leased_units
                for p in pulses
            )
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
                    _unsnooze_role_members(ckpt.snoozed_member_steps, pulses, "Experimenter")
                    reasons.append(
                        f"idle_units_with_queued_experiments("
                        f"queued={non_def_q},free_units={free_u},idle_seconds={idle_gap_s})"
                    )
            else:
                ckpt.seen_idle_queue_gap_watermark = 0

            exp_seats = max(
                1,
                sum(
                    1
                    for r in read_agent_state_rows(target_dir)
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
                    _unsnooze_role_members(ckpt.snoozed_member_steps, pulses, "Experimenter")
                    reasons.append(
                        f"experiment_queue_backlog_pressure("
                        f"queued={non_def_q},tier1_full={tier1_q},oldest_wait_s={oldest_q_s})"
                    )
            elif non_def_q <= 1:
                ckpt.seen_queue_backlog_watermark = 0

        # 1. Cold-start foundation events: coalesce `target_profile.md` and `experiment_runbook.md`
        #    into `baseline_settled` (or the first adaptive check-in) so cold start does not fire
        #    three separate supervision wakeups while `#0` is still being measured.
        shared_dir = target_dir / SHARED_DIR_NAME
        if (
            not workflow.checkpoint.seen_target_profile_ready
            and (shared_dir / "target_profile.md").is_file()
        ):
            workflow.checkpoint.seen_target_profile_ready = True
            if "cold_start_target_profile_ready" not in ckpt.deferred_wake_reasons:
                ckpt.deferred_wake_reasons.append("cold_start_target_profile_ready")

        if (
            not workflow.checkpoint.seen_experiment_runbook_ready
            and (shared_dir / "experiment_runbook.md").is_file()
        ):
            workflow.checkpoint.seen_experiment_runbook_ready = True
            if "cold_start_experiment_runbook_ready" not in ckpt.deferred_wake_reasons:
                ckpt.deferred_wake_reasons.append("cold_start_experiment_runbook_ready")

        baseline_settled = any(
            it.exploration_id == BASELINE_ID and it.status in ("mature", "retired") for it in items
        )
        if not workflow.checkpoint.seen_baseline_settled and baseline_settled:
            workflow.checkpoint.seen_baseline_settled = True
            reasons.append("baseline_settled")

        # 2. Candidate settlements (honoring `settle_batch_size` and `min_quiet_seconds`),
        #    non-advancing stagnation streaks, and external reference lag streaks.
        if items:
            target_landmarks = read_reference_landmarks(target_dir)
            target_slots = read_active_explorer_slot_count(target_dir)
            hardware_settled_candidates = [
                it
                for it in items
                if it.exploration_id != BASELINE_ID
                and it.status in ("mature", "retired", "rejected")
                and (inner_dir is not None or not is_zero_hardware_local_retirement(it))
            ]
            settled_delta = (
                len(hardware_settled_candidates) - workflow.checkpoint.seen_settled_candidate_count
            )
            effective_settle_batch = (
                max(policy.settle_batch_size, 2)
                if target_slots >= 6
                else max(1, policy.settle_batch_size)
            )
            if settled_delta >= effective_settle_batch and not in_quiet_window:
                newly_settled = hardware_settled_candidates[
                    workflow.checkpoint.seen_settled_candidate_count :
                ]
                workflow.checkpoint.seen_settled_candidate_count = len(hardware_settled_candidates)
                settled_tags = ",".join(
                    f"#{it.exploration_id}:{it.status}" for it in newly_settled if it.exploration_id
                )
                reasons.append(f"candidate_nodes_settled({settled_tags})")

            streak = max(
                count_trailing_non_mature_candidates(items),
                compute_settled_since_primary_advance(items, landmarks=target_landmarks),
            )
            if streak == 0:
                workflow.checkpoint.seen_retired_streak_watermark = 0
            elif (
                streak >= stall_threshold
                and streak >= workflow.checkpoint.seen_retired_streak_watermark + stall_threshold
            ):
                workflow.checkpoint.seen_retired_streak_watermark = streak
                reasons.append(f"frontier_stall_streak(non_advancing={streak})")

            self_retire_streak = measure_self_retire_escalation(
                items, active_explorer_slots=target_slots
            )
            if self_retire_streak == 0:
                workflow.checkpoint.seen_self_retire_streak_watermark = 0
            elif self_retire_streak > workflow.checkpoint.seen_self_retire_streak_watermark:
                workflow.checkpoint.seen_self_retire_streak_watermark = self_retire_streak
                reasons.append(
                    f"local_self_retire_without_promotion_streak("
                    f"streak={self_retire_streak},slots={target_slots})"
                )

            zero_hw_streak = count_trailing_zero_hardware_retirements(items)
            zero_hw_threshold = max(2, target_slots)
            if zero_hw_streak < zero_hw_threshold:
                workflow.checkpoint.seen_zero_hardware_retire_watermark = 0
            elif zero_hw_streak > workflow.checkpoint.seen_zero_hardware_retire_watermark:
                workflow.checkpoint.seen_zero_hardware_retire_watermark = zero_hw_streak
                reasons.append(
                    f"zero_hardware_local_self_retire_streak(streak={zero_hw_streak},slots={target_slots})"
                )

            ref_lag = count_settled_candidates_behind_external_reference(target_dir, items)
            if ref_lag == 0:
                workflow.checkpoint.seen_reference_lag_watermark = 0
            elif (
                ref_lag >= stall_threshold
                and ref_lag >= workflow.checkpoint.seen_reference_lag_watermark + stall_threshold
            ):
                workflow.checkpoint.seen_reference_lag_watermark = ref_lag
                reasons.append(f"external_reference_lag_streak(settled_behind_reference={ref_lag})")

            closed_door_streak = count_trailing_closed_door_candidates(items)
            closed_door_threshold = max(stall_threshold, target_slots)
            if closed_door_streak < stall_threshold:
                workflow.checkpoint.seen_closed_door_streak_watermark = 0
            elif (
                inner_dir is None
                and closed_door_streak >= closed_door_threshold
                and closed_door_streak
                >= workflow.checkpoint.seen_closed_door_streak_watermark + stall_threshold
            ):
                workflow.checkpoint.seen_closed_door_streak_watermark = closed_door_streak
                reasons.append(
                    f"closed_door_zero_external_ref_streak("
                    f"streak={closed_door_streak},slots={target_slots})"
                )

        # 2b. When mounted on Layer 2 (`rsi-default`), also monitor the managed Layer-1 inner session
        #     for `2 * stall_threshold` escalations or inner Watchdog abnormal stop.
        inner_has_own_watchdog = False
        if inner_dir is not None:
            inner_wd_snap = workflow.target_monitor.snapshot(
                str(inner_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / "sidecar-watchdog")
            )
            inner_wd_state = inner_wd_snap.state if (inner_wd_snap and inner_wd_snap.exists) else ""
            inner_has_own_watchdog = inner_wd_state == WorkflowState.RUNNING.value
            inner_live = (inner_snap := workflow.target_monitor.snapshot(str(inner_dir))) and (
                inner_snap.state == WorkflowState.RUNNING.value
            )
            if (
                inner_live
                and inner_wd_state
                not in ("", WorkflowState.RUNNING.value, WorkflowState.COMPLETED.value)
                and workflow.checkpoint.seen_inner_watchdog_stopped_state != inner_wd_state
            ):
                workflow.checkpoint.seen_inner_watchdog_stopped_state = inner_wd_state
                reasons.append(f"inner_session({inner_dir.name}): inner_watchdog_{inner_wd_state}")
            elif inner_has_own_watchdog:
                workflow.checkpoint.seen_inner_watchdog_stopped_state = ""
            if not inner_has_own_watchdog:
                inner_key = str(inner_dir.resolve())
                inner_pulses = await asyncio.to_thread(pulse_monitor.sample_session, inner_dir)
                if inner_key not in seeded_inner_keys:
                    pulse_monitor.seed_baseline(inner_key, inner_pulses)
                    seeded_inner_keys.add(inner_key)
                else:
                    inner_suppressed = _resolve_suppressed_routine_members(
                        inner_pulses,
                        policy=policy,
                        snoozed_member_steps=ckpt.snoozed_member_steps,
                        in_quiet_window=in_quiet_window,
                    )
                    for sig in pulse_monitor.evaluate_wakeup_signals(
                        inner_key,
                        inner_pulses,
                        criteria=effective_criteria,
                        suppress_routine_members=inner_suppressed,
                    ):
                        reasons.append(f"inner_session({inner_dir.name}): {sig}")
            inner_stall_step = stall_threshold * 2 if inner_has_own_watchdog else stall_threshold
            inner_db = inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
            if inner_db.is_file():
                with suppress(OSError, ValueError, sqlite3.Error):
                    inner_items, inner_progress = ExplorationPool(
                        inner_dir, read_only=True
                    ).read_progress()
                    inner_blocker = (inner_progress.experiment_blocker or "").strip()
                    if not inner_blocker:
                        workflow.checkpoint.seen_inner_experiment_blocker = ""
                    elif inner_blocker != workflow.checkpoint.seen_inner_experiment_blocker:
                        workflow.checkpoint.seen_inner_experiment_blocker = inner_blocker
                        reasons.append(
                            f"inner_session({inner_dir.name}): exploration_pool_blocked({inner_blocker})"
                        )
                    inner_landmarks = read_reference_landmarks(inner_dir)
                    inner_streak = max(
                        count_trailing_non_mature_candidates(inner_items),
                        compute_settled_since_primary_advance(
                            inner_items, landmarks=inner_landmarks
                        ),
                    )
                    if inner_streak == 0:
                        workflow.checkpoint.seen_inner_retired_streak_watermark = 0
                    elif (
                        inner_streak >= inner_stall_step
                        and inner_streak
                        >= workflow.checkpoint.seen_inner_retired_streak_watermark
                        + inner_stall_step
                    ):
                        workflow.checkpoint.seen_inner_retired_streak_watermark = inner_streak
                        reasons.append(
                            f"inner_session({inner_dir.name}): frontier_stall_streak(non_advancing={inner_streak})"
                        )
                    inner_slots = read_active_explorer_slot_count(inner_dir)
                    inner_self_retire = measure_self_retire_escalation(
                        inner_items, active_explorer_slots=inner_slots
                    )
                    if inner_self_retire == 0:
                        workflow.checkpoint.seen_inner_self_retire_streak_watermark = 0
                    elif (
                        inner_self_retire
                        > workflow.checkpoint.seen_inner_self_retire_streak_watermark
                    ):
                        workflow.checkpoint.seen_inner_self_retire_streak_watermark = (
                            inner_self_retire
                        )
                        reasons.append(
                            f"inner_session({inner_dir.name}): local_self_retire_without_promotion_streak("
                            f"streak={inner_self_retire},slots={inner_slots})"
                        )
                    inner_zero_hw = count_trailing_zero_hardware_retirements(inner_items)
                    inner_zero_hw_threshold = (
                        max(2, inner_slots) * 2 if inner_has_own_watchdog else max(2, inner_slots)
                    )
                    if inner_zero_hw < inner_zero_hw_threshold:
                        workflow.checkpoint.seen_inner_zero_hardware_retire_watermark = 0
                    elif (
                        inner_zero_hw
                        > workflow.checkpoint.seen_inner_zero_hardware_retire_watermark
                    ):
                        workflow.checkpoint.seen_inner_zero_hardware_retire_watermark = (
                            inner_zero_hw
                        )
                        reasons.append(
                            f"inner_session({inner_dir.name}): zero_hardware_local_self_retire_streak("
                            f"streak={inner_zero_hw},slots={inner_slots})"
                        )
                    inner_ref_lag = count_settled_candidates_behind_external_reference(
                        inner_dir, inner_items
                    )
                    if inner_ref_lag == 0:
                        workflow.checkpoint.seen_inner_reference_lag_watermark = 0
                    elif (
                        inner_ref_lag >= inner_stall_step
                        and inner_ref_lag
                        >= workflow.checkpoint.seen_inner_reference_lag_watermark + inner_stall_step
                    ):
                        workflow.checkpoint.seen_inner_reference_lag_watermark = inner_ref_lag
                        reasons.append(
                            f"inner_session({inner_dir.name}): external_reference_lag_streak("
                            f"settled_behind_reference={inner_ref_lag})"
                        )
                    inner_closed_door = count_trailing_closed_door_candidates(inner_items)
                    inner_closed_step = max(inner_stall_step, inner_slots)
                    if inner_closed_door < stall_threshold:
                        workflow.checkpoint.seen_inner_closed_door_streak_watermark = 0
                    elif (
                        inner_closed_door >= inner_closed_step
                        and inner_closed_door
                        >= workflow.checkpoint.seen_inner_closed_door_streak_watermark
                        + inner_stall_step
                    ):
                        workflow.checkpoint.seen_inner_closed_door_streak_watermark = (
                            inner_closed_door
                        )
                        reasons.append(
                            f"inner_session({inner_dir.name}): closed_door_zero_external_ref_streak("
                            f"streak={inner_closed_door},slots={inner_slots})"
                        )

        # 3. Dynamic expected check-in point derived from live experiment estimates, node p50, or
        #    bounded fallback pacing (covering cold-start and outer RSI fallback supervision).
        ckpt = workflow.checkpoint
        if inner_has_own_watchdog:
            target_snap = (
                workflow.target_monitor.snapshot(str(target_dir)) if parent is None else None
            )
            if target_snap is not None:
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
        if ckpt.next_check_at_epoch is None:
            derived_horizon = _cap_watchdog_checkin_horizon(
                workflow,
                target_dir,
                derive_watchdog_checkin_horizon_seconds(
                    workflow,
                    target_dir,
                    inner_dir=inner_dir if inner_has_own_watchdog else None,
                ),
                pulses=pulses,
                has_active_items=has_active_pool_items,
                inner_dir=inner_dir,
            )
            if derived_horizon is not None and derived_horizon > 0:
                ckpt.next_check_after_seconds = derived_horizon
                ckpt.next_check_at_epoch = now_wall + float(derived_horizon)
        else:
            max_due = now_wall + float(MAX_WATCHDOG_CHECKIN_SECONDS)
            if ckpt.next_check_at_epoch > max_due and _has_live_workers_or_experiments(
                workflow,
                target_dir,
                pulses=pulses,
                has_active_items=has_active_pool_items,
                inner_dir=inner_dir,
            ):
                ckpt.next_check_after_seconds = MAX_WATCHDOG_CHECKIN_SECONDS
                ckpt.next_check_at_epoch = max_due
        if ckpt.next_check_at_epoch is not None and now_wall >= ckpt.next_check_at_epoch:
            ckpt.next_check_at_epoch = None
            reasons.append("scheduled_adaptive_checkin")

        if reasons:
            if len(hardware_settled_candidates) > ckpt.seen_settled_candidate_count:
                newly_settled = hardware_settled_candidates[ckpt.seen_settled_candidate_count :]
                ckpt.seen_settled_candidate_count = len(hardware_settled_candidates)
                settled_tags = ",".join(
                    f"#{it.exploration_id}:{it.status}" for it in newly_settled if it.exploration_id
                )
                if settled_tags:
                    reasons.append(f"candidate_nodes_settled({settled_tags})")
            if ckpt.deferred_wake_reasons:
                reasons.extend(ckpt.deferred_wake_reasons)
                ckpt.deferred_wake_reasons.clear()
            return list(dict.fromkeys(reasons)), pulses

        if parent is None:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            if not isinstance(rec, dict) or rec.get("state") != WorkflowState.RUNNING.value:
                return ["standalone_reference_inspection"], pulses

        wait_events = [workflow.stop_requested.wait(), workflow.operator_interrupt.wait()]
        if parent is not None:
            parent_wake = getattr(parent, "watchdog_wake", None)
            if isinstance(parent_wake, asyncio.Event):
                wait_events.append(parent_wake.wait())
        try:
            await asyncio.wait_for(
                workflow.wait_for_first_signal(*wait_events),
                timeout=ANOMALY_POLL_SECONDS,
            )
            workflow.operator_interrupt.clear()
        except TimeoutError:
            pass
    return [], ()


async def maybe_rotate_watchdog_causally(
    workflow: SidecarWatchdogWorkflow,
    auditor: AuditorAgent,
    target_dir: Path,
) -> None:
    """Rotate `AuditorAgent` strictly on missed-interception accountability, RSI reset, or context degradation."""
    parent = workflow.attached_parent
    faults: list[DeadEndAutopsy] = []
    reset_reasons: list[str] = []

    if parent is not None:
        consume_faults = getattr(parent, "consume_watchdog_accountability_faults", None)
        if callable(consume_faults):
            for node_id, rejection_reason in consume_faults(workflow.checkpoint.observed_node_ids):
                reset_reasons.append(f"missed_interception_on_node_#{node_id}")
                faults.append(
                    DeadEndAutopsy(
                        attempted_route=f"Previous Watchdog passed in-flight node #{node_id} via `observe`.",
                        physical_falsification=(
                            f"Blind Checker rejected #{node_id} for directional/bloat defect: {rejection_reason}"
                        ),
                    )
                )

    reset_marker = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
    if reset_marker.is_file():
        note = ""
        with suppress(OSError):
            note = reset_marker.read_text(encoding="utf-8", errors="replace").strip()
            reset_marker.unlink(missing_ok=True)
        reset_reasons.append("rsi_supervisor_watchdog_replacement")
        if note:
            faults.append(
                DeadEndAutopsy(
                    attempted_route="Previous Watchdog oversight posture flagged by outer RSI Supervisor.",
                    physical_falsification=note[:400],
                )
            )

    if reset_reasons:
        workflow.checkpoint.observed_node_ids.clear()
        workflow.checkpoint.wake_policy = WatchdogWakePolicy()
        workflow.checkpoint.quiet_until_epoch = None
        workflow.checkpoint.snoozed_member_steps.clear()
        workflow.checkpoint.deferred_wake_reasons.clear()
        await auditor.reset_conversation()
        principle_facts = tuple(
            VerifiedFact(
                source=str(path),
                fact="Primary cross-layer principle and code/doc guide; re-read directly on Turn 1.",
            )
            for path in resolve_principle_paths(("oversight", "eval", "code_style"))
        )
        briefing = Turn1Briefing(
            kind="kick",
            attribution_categories=("stochastic_worker_drift",),
            clarified_stage_goal=(
                "Re-read `workflows/principles/` and `shared/operator_intent.md`, read candidate "
                "workspaces' modified core source files and upstream/downstream call chains in full "
                "(never judging from `numstat` or isolated `git diff` snippets alone), and open raw "
                "`artifacts/` outputs and training/execution logs directly before every audit verdict."
            ),
            applicable_principles=(
                "Never stop at `git diff` snippets, `numstat` counters, or `record.md` narratives: read modified core workspace source files and their upstream/downstream call chains in full, inspect `shared/` behavioral probes, and open raw `artifacts/` outputs and execution logs directly while re-reading `workflows/principles/` on every check-in.",
                "Audit both yourself and visible roles against corruption: verify your own prior expectations and guard against rubber-stamp `observe`, missed interceptions, or nitpicking; cross-check `Checker`-approved `mature` nodes at Layer 1 (demoting/invalidating flawed promotions via `repair_pool`), and at Layer 2 audit both `Supervisor`/outer `Checker` and managed Layer-1 workers, inner `Watchdog`, and inner `Checker`.",
                "Judge work by real user outcome per unit time and compute cost: stand on the strongest available open-source floor first, verify that the core mechanism genuinely fires by unpacking real output behavior distributions, and stay in tight tracking posture until training genuinely converges along its trajectory to the expected target level rather than relaxing after non-crashing smoke checks or mid-run plateaus.",
                "Focus structural oversight on subsystem net simplicity, official target-framework idioms, single-owner deep modules (preserving `git log` physical safeguards and synchronized reader-facing docs), real end-to-end verification, and positive causal `Turn1Briefing` handoffs without surface syntax policing or local code patch recipes.",
            ),
            observed_defect_phenomena=tuple(reset_reasons),
            verified_code_and_env_facts=principle_facts,
            falsified_dead_ends=tuple(faults),
            invariants_and_acceptance=(
                "Re-read `workflows/principles/` guides and cite verified first-hand workspace source and raw `artifacts/` paths plus explicit plain-language principles before choosing `observe` or issuing an intervention.",
            ),
        )
        write_pending_turn1_briefing(
            workflow.workflow_runtime_directory,
            auditor.get_full_name(),
            kind="kick",
            reason=", ".join(reset_reasons),
            role=auditor.role_name,
            planned=True,
            briefing=briefing,
        )
        return

    await workflow.rotate_lead_if_needed(auditor, allow_active_worktree_relay=True)


async def apply_watchdog_decision(
    workflow: SidecarWatchdogWorkflow,
    auditor: AuditorAgent,
    decision: WatchdogDecision,
    *,
    target_dir: Path,
    pulses: Sequence[MemberInFlightPulse],
    review_number: int,
) -> dict[str, object]:
    """Execute `WatchdogDecision` against the target session and selectively publish `WatchdogReports`."""
    parent = workflow.attached_parent
    cleaned_summary = decision.summary.strip()
    cleaned_check = decision.corruption_self_and_peer_check.strip()
    cleaned_ambiguity = (decision.intent_ambiguity_notice or "").strip()
    cleaned_graduation = (decision.upstream_graduation_note or "").strip()

    report_lines: list[str] = []
    applied_meta: dict[str, object] = {"action": decision.action, "report_published": False}

    if cleaned_ambiguity and parent is not None:
        parent.notify_intent_ambiguity(
            cleaned_ambiguity,
            source=auditor.get_full_name(),
        )
        report_lines.append(f"- Escalation to Coordinator: {cleaned_ambiguity}")

    if cleaned_graduation and parent is not None:
        grad_path = await asyncio.to_thread(
            parent.record_upstream_graduation_note,
            cleaned_graduation,
            source=auditor.get_full_name(),
            review_number=review_number,
            inspected_paths=decision.inspected_paths,
        )
        applied_meta["upstream_graduation_path"] = str(grad_path)
        report_lines.append(f"- Upstream graduation recorded (`{grad_path}`): {cleaned_graduation}")

    applied_policy: dict[str, int] = {}
    if parent is not None and (
        decision.max_inflight_syntheses is not None
        or decision.min_non_merge_nodes_between_syntheses is not None
        or decision.impasse_restudy_streak is not None
    ):
        policy_hook = getattr(parent, "apply_watchdog_exploration_policy", None)
        if callable(policy_hook):
            applied_policy = policy_hook(
                max_inflight_syntheses=decision.max_inflight_syntheses,
                min_non_merge_nodes_between_syntheses=(
                    decision.min_non_merge_nodes_between_syntheses
                ),
                impasse_restudy_streak=decision.impasse_restudy_streak,
            )
            if applied_policy:
                applied_meta["exploration_policy"] = applied_policy
                report_lines.append(f"- Exploration cadence policy updated: {applied_policy}")

    async def _invoke_parent_steers(
        payload: Mapping[str, str],
        *,
        preempt: bool,
    ) -> list[str]:
        if not payload or parent is None:
            return []
        steer_hook = getattr(parent, "execute_watchdog_steers", None)
        if not callable(steer_hook):
            return []
        kwargs: dict[str, object] = {"sender": auditor.get_full_name()}
        with suppress(TypeError, ValueError):
            if "preempt" in inspect.signature(steer_hook).parameters:
                kwargs["preempt"] = preempt
        return await steer_hook(payload, **kwargs)

    queued_payload: dict[str, str] = {}
    if decision.action == "queue_steer":
        queued_payload.update(decision.steers)
    queued_payload.update(decision.queued_steers)

    if decision.action == "observe":
        active_ids = [eid for p in pulses for eid in p.item_ids if eid and eid != BASELINE_ID]
        for eid in active_ids:
            if eid not in workflow.checkpoint.observed_node_ids:
                workflow.checkpoint.observed_node_ids.append(eid)

    elif decision.action == "preempt_steer" and parent is not None:
        steered_targets = await _invoke_parent_steers(decision.steers, preempt=True)
        applied_meta["steered_members"] = steered_targets
        for target_member, steer_text in decision.steers.items():
            report_lines.append(f"- Preempt-steered `{target_member}`: {steer_text}")

    elif decision.action == "kick_respawn" and parent is not None:
        assert decision.kick_target_member is not None and decision.kick_briefing is not None
        kick_hook = getattr(parent, "execute_watchdog_kick", None)
        kicked_ok = False
        preserve_node = decision.kick_disposition == "preserve_node"
        if callable(kick_hook):
            kick_kwargs: dict[str, object] = {
                "briefing": decision.kick_briefing,
                "reason": cleaned_summary,
                "requires_restudy": decision.kick_requires_restudy,
                "sender": auditor.get_full_name(),
            }
            with suppress(TypeError, ValueError):
                if "preserve_node" in inspect.signature(kick_hook).parameters:
                    kick_kwargs["preserve_node"] = preserve_node
            kicked_ok = await kick_hook(decision.kick_target_member, **kick_kwargs)
        applied_meta["kicked_member"] = decision.kick_target_member
        applied_meta["kick_disposition"] = decision.kick_disposition
        applied_meta["kick_applied"] = kicked_ok
        report_lines.append(
            f"- Direct `<1s` `kick_and_respawn` on `{decision.kick_target_member}` "
            f"(applied={kicked_ok}, disposition={decision.kick_disposition}, "
            f"reset_to={'STUDY_PRIMARY' if decision.kick_requires_restudy else 'SELECT_DIRECTION'})"
        )

    elif decision.action == "repair_pool" and parent is not None:
        repair_hook = getattr(parent, "execute_watchdog_pool_repair", None)
        if callable(repair_hook):
            repaired = await repair_hook(
                invalidate_node_ids=decision.invalidate_node_ids,
                demote_mature_node_ids=decision.demote_mature_node_ids,
                role_quotas=decision.role_quotas,
                reason=cleaned_summary,
            )
            applied_meta["pool_repair"] = repaired
            report_lines.append(f"- Pool integrity repair: {repaired}")

    if queued_payload and parent is not None:
        queued_targets = await _invoke_parent_steers(queued_payload, preempt=False)
        applied_meta["queued_steered_members"] = queued_targets
        for target_member, steer_text in queued_payload.items():
            report_lines.append(f"- Queued step-boundary note for `{target_member}`: {steer_text}")

    is_intervention = (
        decision.action != "observe"
        or bool(queued_payload)
        or bool(cleaned_ambiguity)
        or bool(cleaned_graduation)
        or bool(applied_policy)
    )
    should_publish = (
        parent is None or is_intervention or bool(cleaned_summary) or bool(cleaned_check)
    )
    if not should_publish:
        return applied_meta

    def publish_report_sync() -> Path:
        report_root = target_dir if parent is not None else workflow.session_directory
        reports = WatchdogReports(report_root)
        report_num = reports.next_available_review_number(auditor.agent_name, review_number)
        draft_path = reports.start_review(auditor.agent_name, report_num)
        header_lines = [
            f"# Watchdog Review #{report_num} (`{decision.action}`)",
            "",
        ]
        if cleaned_summary:
            header_lines.append(f"- Diagnosis: {cleaned_summary}")
        if cleaned_check:
            header_lines.append(f"- Self & peer check: {cleaned_check}")
        header_lines.append(
            "- Inspected primary files: " + ", ".join(f"`{p}`" for p in decision.inspected_paths)
        )
        if decision.stated_principles:
            header_lines.append("- Applied principles:")
            for principle_line in decision.stated_principles:
                header_lines.append(f"  - {principle_line}")
        header_lines.extend(report_lines)
        write_private_text(draft_path, "\n".join(header_lines) + "\n")
        return reports.publish(
            draft_path,
            draft_path,
            is_intervention=(decision.action != "observe" or bool(queued_payload)),
        )

    published_path = await asyncio.to_thread(publish_report_sync)
    applied_meta["report_published"] = True
    applied_meta["report_path"] = str(published_path)
    return applied_meta


def resolve_target_workflow_definition(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path | None,
) -> object | None:
    """Return `workflow.attached_parent` or the target session's loaded workflow class."""
    if workflow.attached_parent is not None:
        return workflow.attached_parent
    if target_dir is None or not target_dir.is_dir():
        return None
    saved_name = WorkflowRunner.infer_saved_workflow_name(target_dir)
    if not saved_name:
        return None
    with suppress(Exception):
        return load_workflow_class(saved_name)
    return None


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


def resolve_preemptable_target_roles(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path | None,
) -> frozenset[str]:
    """Read workflow-declared `watchdog_preemptable_role_names` for the monitored target session."""
    target_definition = resolve_target_workflow_definition(workflow, target_dir)
    if target_definition is None:
        return frozenset()
    declared = getattr(target_definition, "watchdog_preemptable_role_names", frozenset())
    if isinstance(declared, frozenset | set):
        return frozenset(str(role) for role in declared)
    return frozenset()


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
    explicit = getattr(target_definition, "watchdog_edit_exempt_role_names", None)
    if isinstance(explicit, frozenset | set):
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
        lead_role_cls = getattr(target_cls, "lead_role_cls", None)
        lead_role_name = getattr(lead_role_cls, "role_name", None)
        if isinstance(lead_role_name, str) and lead_role_name.strip():
            return frozenset({lead_role_name.strip()})
    return frozenset()


def resolve_steerable_target_members(
    workflow: SidecarWatchdogWorkflow,
) -> tuple[dict[str, str], list[str]]:
    """Return `(alias_to_canonical_member, sorted_canonical_members)` for preemptable active members."""
    alias_map: dict[str, str] = {}
    canonical_names: list[str] = []
    parent = workflow.attached_parent
    target_dir = workflow.resolve_target_session_dir()
    preemptable_roles = resolve_preemptable_target_roles(workflow, target_dir)
    if parent is not None:
        members = (
            *tuple(parent.agent_scheduler.active_agents),
            *tuple(parent.agent_scheduler.dormant_agents),
        )
        for member in members:
            if (
                member.agent_runtime.closed
                or member.state in (AgentState.RETIRED, AgentState.FAILED)
                or member.role_name not in preemptable_roles
            ):
                continue
            full_name = member.get_full_name()
            if full_name not in canonical_names:
                canonical_names.append(full_name)
            alias_map[full_name] = full_name
            alias_map.setdefault(member.agent_name, full_name)
        explorers_driver = getattr(parent, "explorers", None)
        raw_slots = getattr(explorers_driver, "slots", None)
        if "Explorer" in preemptable_roles and isinstance(raw_slots, Sequence):
            for slot in raw_slots:
                if getattr(slot, "agent", None) is not None:
                    continue
                if getattr(slot, "active_item_id", None) is None:
                    continue
                slot_idx = int(getattr(slot, "slot_index", 0))
                short_name = str(
                    getattr(slot, "saved_agent_name", None) or f"explorer-{slot_idx + 1}"
                )
                full_name = f"explorers/{short_name}"
                if full_name not in canonical_names:
                    canonical_names.append(full_name)
                alias_map.setdefault(full_name, full_name)
                alias_map.setdefault(short_name, full_name)
        canonical_names.sort()
        return alias_map, canonical_names

    if target_dir is not None and target_dir.is_dir():
        for row in read_agent_state_rows(target_dir):
            role = str(row.get("role") or "").strip()
            state = str(row.get("state") or "").strip().lower()
            full_name = str(row.get("member") or "").strip()
            if not full_name or role not in preemptable_roles or state in ("retired", "failed"):
                continue
            if full_name not in canonical_names:
                canonical_names.append(full_name)
            alias_map[full_name] = full_name
            short_name = full_name.rsplit("/", 1)[-1]
            alias_map.setdefault(short_name, full_name)
    canonical_names.sort()
    return alias_map, canonical_names


def derive_watchdog_checkin_horizon_seconds(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    inner_dir: Path | None = None,
    fallback_elapsed_seconds: float = 0.0,
) -> int | None:
    """Derive a bounded fallback check-in interval from active experiment leases, node p50, or turn pacing."""
    live_estimates: list[int] = []
    parent = workflow.attached_parent
    if parent is not None:
        experiments = getattr(parent, "experiments", None)
        active_leases = getattr(experiments, "active_leases", None)
        if isinstance(active_leases, Mapping):
            for lease in active_leases.values():
                est = getattr(lease, "estimated_seconds", None)
                if isinstance(est, int | float) and not isinstance(est, bool) and int(est) > 0:
                    live_estimates.append(int(est))
                else:
                    chk = getattr(lease, "check_after_seconds", None)
                    if isinstance(chk, int | float) and not isinstance(chk, bool) and int(chk) > 0:
                        live_estimates.append(round(float(chk)))
    snap = workflow.target_monitor.snapshot(str(target_dir))
    if inner_dir is not None:
        inner_snap = workflow.target_monitor.snapshot(str(inner_dir))
        inner_base = derive_session_checkin_horizon_seconds(
            inner_snap,
            fallback_elapsed_seconds=fallback_elapsed_seconds,
        )
        if inner_base is not None and inner_base > 0:
            return max(inner_base * 2, 180)
        outer_base = derive_session_checkin_horizon_seconds(
            snap,
            active_estimated_seconds=live_estimates,
            fallback_elapsed_seconds=fallback_elapsed_seconds,
        )
        return max(outer_base * 2, 180) if outer_base is not None else None
    return derive_session_checkin_horizon_seconds(
        snap,
        active_estimated_seconds=live_estimates,
        fallback_elapsed_seconds=fallback_elapsed_seconds,
    )


def resolve_target_task_declaration_path(target_dir: Path | None) -> Path | None:
    """Resolve the latest persisted raw task declaration file inside `target_dir`, if present."""
    if target_dir is None or not target_dir.is_dir():
        return None
    resolved_root = target_dir.resolve()
    for rev_dir in (
        resolved_root / WorkflowConfig.RUNTIME_DIR_NAME / "task",
        resolved_root / "revisions",
    ):
        if not rev_dir.is_dir():
            continue
        numbered: list[tuple[int, Path]] = []
        for entry in rev_dir.glob("revision_*.json"):
            if not entry.is_file():
                continue
            stem_num = entry.stem.removeprefix("revision_")
            if stem_num.isdigit():
                numbered.append((int(stem_num), entry.resolve()))
        if numbered:
            numbered.sort(key=lambda pair: pair[0])
            return numbered[-1][1]
    for fallback in (
        resolved_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "source_task.md",
        resolved_root / "task.json",
    ):
        if fallback.is_file():
            return fallback.resolve()
    return None


def normalize_watchdog_member_key(raw_key: str) -> str:
    """Strip outer whitespace, single/double quotes, and backticks from a target member identifier."""
    cleaned = raw_key.strip()
    while len(cleaned) >= 2 and cleaned[0] in "'\"`" and cleaned[-1] == cleaned[0]:
        cleaned = cleaned[1:-1].strip()
    return cleaned.strip("'\"` \t\r\n")


def format_active_wake_policy_summary(
    policy: WatchdogWakePolicy,
    *,
    snoozed_member_steps: Mapping[str, tuple[str, list[str]]] | None = None,
) -> str:
    """Format non-default `WatchdogWakePolicy` settings in plain natural prose (empty when default)."""
    parts: list[str] = []
    if policy.min_quiet_seconds > 0:
        parts.append(f"quiet window {policy.min_quiet_seconds}s")
    if policy.step_churn_tool_calls is not None:
        parts.append(
            "routine step-churn wakeup disabled"
            if policy.step_churn_tool_calls == 0
            else f"step-churn stride {policy.step_churn_tool_calls} calls"
        )
    if policy.max_turn_micro_slice_reads is not None:
        parts.append(
            "micro-slice wakeup disabled"
            if policy.max_turn_micro_slice_reads == 0
            else f"micro-slice threshold {policy.max_turn_micro_slice_reads} reads"
        )
    if policy.min_unprobed_writes is not None:
        parts.append(
            "unprobed-writes wakeup disabled"
            if policy.min_unprobed_writes == 0
            else f"unprobed-writes threshold {policy.min_unprobed_writes}"
        )
    if policy.settle_batch_size > 1:
        parts.append(f"settle batch size {policy.settle_batch_size}")
    if policy.frontier_stall_threshold != DEFAULT_FRONTIER_STALL_THRESHOLD:
        parts.append(f"frontier stall threshold {policy.frontier_stall_threshold}")
    if policy.high_spend_zero_probe_tokens != DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS:
        parts.append(
            "zero-probe spend wakeup disabled"
            if policy.high_spend_zero_probe_tokens == 0
            else f"zero-probe spend threshold {policy.high_spend_zero_probe_tokens:,} tokens"
        )
    if not policy.wake_on_intent_update:
        parts.append("routine intent updates buffered")
    if policy.focus_members:
        parts.append("focused on " + ", ".join(f"`{m}`" for m in policy.focus_members))
    active_snoozed = (
        list(snoozed_member_steps)
        if snoozed_member_steps
        else list(policy.snooze_members_until_step_change)
    )
    if active_snoozed:
        parts.append("step-snoozed on " + ", ".join(f"`{m}`" for m in active_snoozed))
    return "; ".join(parts)


def _build_inflight_criteria(policy: WatchdogWakePolicy) -> InFlightWakeCriteria:
    """Translate `WatchdogWakePolicy` into an `InFlightWakeCriteria` snapshot."""
    return InFlightWakeCriteria(
        step_churn_tool_calls=(
            policy.step_churn_tool_calls
            if policy.step_churn_tool_calls is not None
            else _DEFAULT_WATCHDOG_STEP_CHURN_CALLS
        ),
        max_turn_micro_slice_reads=(
            policy.max_turn_micro_slice_reads
            if policy.max_turn_micro_slice_reads is not None
            else _DEFAULT_WATCHDOG_MICRO_SLICE_READS
        ),
        min_unprobed_writes=(
            policy.min_unprobed_writes
            if policy.min_unprobed_writes is not None
            else _DEFAULT_WATCHDOG_UNPROBED_WRITES
        ),
    )


def _member_matches_policy_list(member: str, entries: Sequence[str]) -> bool:
    """Return whether `member` (`workgroup/agent`) matches any full or short name in `entries`."""
    if not entries:
        return False
    short = member.rsplit("/", 1)[-1]
    return any(entry in (member, short) for entry in entries)


def _resolve_known_target_member_aliases(workflow: SidecarWatchdogWorkflow) -> dict[str, str]:
    """Map full and short member names across the monitored target session to `<workgroup>/<agent>`."""
    alias_map, _ = resolve_steerable_target_members(workflow)
    aliases = dict(alias_map)
    target_dir = workflow.resolve_target_session_dir()
    if target_dir is not None and target_dir.is_dir():
        for row in read_agent_state_rows(target_dir):
            full_name = str(row.get("member") or "").strip()
            if not full_name:
                continue
            aliases.setdefault(full_name, full_name)
            aliases.setdefault(full_name.rsplit("/", 1)[-1], full_name)
    return aliases


def _update_snoozed_member_steps(
    workflow: SidecarWatchdogWorkflow,
    *,
    decision: WatchdogDecision,
    pulses: Sequence[MemberInFlightPulse],
) -> None:
    """Incrementally merge `(step, item_ids)` step-snoozes and drop unsnoozed, focused, or steered members."""
    ckpt = workflow.checkpoint
    policy = decision.wake_policy if decision.wake_policy is not None else ckpt.wake_policy
    pulse_by_key: dict[str, MemberInFlightPulse] = {}
    for pulse in pulses:
        pulse_by_key[pulse.member] = pulse
        pulse_by_key.setdefault(pulse.member.rsplit("/", 1)[-1], pulse)

    merged_snoozed: dict[str, tuple[str, list[str]]] = {}
    for member_name, anchor in ckpt.snoozed_member_steps.items():
        if _member_matches_policy_list(
            member_name, policy.focus_members
        ) or _member_matches_policy_list(member_name, policy.unsnooze_members):
            continue
        matched = pulse_by_key.get(member_name)
        if (
            matched is not None
            and (
                (matched.step or "").strip().lower(),
                list(matched.item_ids),
            )
            == anchor
        ):
            merged_snoozed[matched.member] = anchor

    if decision.wake_policy is not None:
        for target in policy.snooze_members_until_step_change:
            if _member_matches_policy_list(
                target, policy.focus_members
            ) or _member_matches_policy_list(target, policy.unsnooze_members):
                continue
            matched = pulse_by_key.get(target)
            if matched is not None:
                merged_snoozed[matched.member] = (
                    (matched.step or "").strip().lower(),
                    list(matched.item_ids),
                )

    intervened = set(decision.steers) if decision.action == "preempt_steer" else set()
    if decision.kick_target_member:
        intervened.add(decision.kick_target_member)
    for target in intervened:
        merged_snoozed.pop(target, None)
        for existing in list(merged_snoozed):
            if existing.rsplit("/", 1)[-1] == target:
                merged_snoozed.pop(existing, None)
    ckpt.snoozed_member_steps = merged_snoozed


def _unsnooze_role_members(
    snoozed_member_steps: dict[str, tuple[str, list[str]]],
    pulses: Sequence[MemberInFlightPulse],
    role_name: str,
) -> None:
    """Drop active step-snoozes matching `role_name` when a Priority-0 throughput alert fires."""
    if not snoozed_member_steps:
        return
    role_prefix = role_name.lower()
    role_members = {p.member for p in pulses if (p.role or "") == role_name}
    for key in list(snoozed_member_steps):
        short = key.rsplit("/", 1)[-1].lower()
        if key in role_members or short == role_prefix or short.startswith(f"{role_prefix}-"):
            snoozed_member_steps.pop(key, None)


def _resolve_suppressed_routine_members(
    pulses: Sequence[MemberInFlightPulse],
    *,
    policy: WatchdogWakePolicy,
    snoozed_member_steps: dict[str, tuple[str, list[str]]],
    in_quiet_window: bool,
) -> frozenset[str]:
    """Prune expired step-snoozes and return members whose routine pulse wakeups are currently muted."""
    suppressed: set[str] = set()
    for pulse in pulses:
        cur_anchor = ((pulse.step or "").strip().lower(), list(pulse.item_ids))
        matched_snooze_key = (
            pulse.member
            if pulse.member in snoozed_member_steps
            else (
                short
                if (short := pulse.member.rsplit("/", 1)[-1]) in snoozed_member_steps
                else None
            )
        )
        is_snoozed = False
        if matched_snooze_key is not None:
            if snoozed_member_steps[matched_snooze_key] == cur_anchor:
                is_snoozed = True
            else:
                snoozed_member_steps.pop(matched_snooze_key, None)
        if _member_matches_policy_list(pulse.member, policy.focus_members):
            continue
        if in_quiet_window or is_snoozed:
            suppressed.add(pulse.member)
    return frozenset(suppressed)


def _has_live_workers_or_experiments(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    has_active_items: bool | None = None,
    inner_dir: Path | None = None,
) -> bool:
    """Return whether non-Coordinator workers or queued/running experiments are active."""
    if has_active_items:
        return True
    for pulse in pulses:
        role_low = (pulse.role or "").strip().lower()
        if role_low != "coordinator" and pulse.member != "global/coordinator":
            return True
    parent = workflow.attached_parent
    if parent is not None:
        experiments = getattr(parent, "experiments", None)
        active_leases = getattr(experiments, "active_leases", None)
        if isinstance(active_leases, Mapping) and active_leases:
            return True
    scan_dirs = (inner_dir,) if has_active_items is not None else (target_dir, inner_dir)
    for candidate_dir in scan_dirs:
        if candidate_dir is None or not candidate_dir.is_dir():
            continue
        snap = workflow.target_monitor.snapshot(str(candidate_dir))
        if snap is not None and (
            snap.live_running_worker_agents > 0
            or snap.experimenting_items > 0
            or snap.queued_items > 0
        ):
            return True
    return False


def _cap_watchdog_checkin_horizon(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    raw_seconds: int | None,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    has_active_items: bool | None = None,
    inner_dir: Path | None = None,
) -> int | None:
    """Enforce `MAX_WATCHDOG_CHECKIN_SECONDS` whenever live workers or experiments are running."""
    if raw_seconds is None or raw_seconds <= 0:
        return None
    capped = int(raw_seconds)
    if capped > MAX_WATCHDOG_CHECKIN_SECONDS and _has_live_workers_or_experiments(
        workflow,
        target_dir,
        pulses=pulses,
        has_active_items=has_active_items,
        inner_dir=inner_dir,
    ):
        return MAX_WATCHDOG_CHECKIN_SECONDS
    return capped
