# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous KV-cached `AuditorAgent` loop, causal event wakeups, dynamic pacing, and `<1s` kicks."""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes import task_state
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    is_zero_hardware_local_retirement,
)
from forersi.workflow_runtimes.inflight_pulse import (
    MemberInFlightPulse,
    read_agent_state_rows,
    read_pool_items_safe,
)
from forersi.workflow_runtimes.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.loader import load_workflow_class
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_monitor import (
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

from .checkpoint import (
    DEFAULT_FRONTIER_STALL_THRESHOLD,
    DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS,
    WatchdogInterventionRecord,
    WatchdogWakePolicy,
    build_inflight_criteria,
    capture_applied_interventions,
    format_active_wake_policy_summary,
    member_matches_policy_list,
    normalize_watchdog_member_key,
    reconcile_pending_interventions,
)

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
FRONTIER_STALL_THRESHOLD = DEFAULT_FRONTIER_STALL_THRESHOLD
HIGH_SPEND_ZERO_PROBE_TOKENS = DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS
MAX_WATCHDOG_CHECKIN_SECONDS = 1800
ANOMALY_POLL_SECONDS = 0.4
_IDLE_QUEUE_LAUNCH_GRACE_SECONDS = 90
_INFLECTION_WAKE_TOKENS = (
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
    "WatchdogInterventionRecord",
    "WatchdogKickDisposition",
    "WatchdogWakePolicy",
    "format_active_wake_policy_summary",
    "normalize_watchdog_member_key",
    "resolve_target_task_declaration_path",
    "run_watchdog_loop",
]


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
        description="Optional self-and-peer honesty check populated when publishing a report or intervention.",
    )
    stated_principles: list[RequiredText] = Field(
        default_factory=list,
        description="Optional governing principles applied when publishing a report or intervention.",
    )
    steers: dict[SingleLineText, RequiredText] = Field(
        default_factory=dict,
        description="Map `<workgroup>/<agent>` (or `<agent>`) to direct, candid tech-lead feedback.",
    )
    queued_steers: dict[SingleLineText, RequiredText] = Field(
        default_factory=dict,
        description="Non-interrupting notes queued into `<workgroup>/<agent>`'s inbox for the next step boundary.",
    )
    kick_target_member: SingleLineText | None = Field(
        default=None,
        description="For `kick_respawn`: target `<workgroup>/<agent>` (or `<agent>`) to kill and respawn clean.",
    )
    kick_requires_restudy: bool = Field(
        default=False,
        description="When `True`, reset the respawned Explorer slot into `STUDY_PRIMARY` instead of `SELECT_DIRECTION`.",
    )
    kick_disposition: WatchdogKickDisposition = Field(
        default="reset_and_retire",
        description="`'preserve_node'` continues in place with preserved drafts; `'reset_and_retire'` archives the diff and retires the node.",
    )
    kick_briefing: Turn1Briefing | None = Field(
        default=None,
        description="Four-section de-poisoned `Turn1Briefing` (zero bureaucratic boilerplate, zero code patch recipes).",
    )
    intent_ambiguity_notice: str | None = Field(
        default=None,
        description="Optional non-blocking escalation to `Coordinator` on genuine requirement or shared-constraint friction.",
    )
    upstream_graduation_note: str | None = Field(
        default=None,
        description="Optional verified workflow, harness, or runtime gap recorded into `shared/upstream_graduation.md`.",
    )
    invalidate_node_ids: list[SingleLineText] = Field(default_factory=list)
    demote_mature_node_ids: list[SingleLineText] = Field(default_factory=list)
    role_quotas: dict[SingleLineText, int | Literal["unlimited"]] = Field(default_factory=dict)
    max_inflight_syntheses: int | None = Field(default=None, ge=0)
    min_non_merge_nodes_between_syntheses: int | None = Field(default=None, ge=0)
    impasse_restudy_streak: int | None = Field(default=None, ge=1)
    next_check_after_seconds: int | None = Field(default=None, ge=1)
    expected_delta_evidence: str = Field(default="")
    horizon_mode: WatchdogHorizonMode = Field(default="tight")
    wake_policy: WatchdogWakePolicy | None = Field(default=None)

    @field_validator("steers", "queued_steers", mode="before")
    @classmethod
    def normalize_steers_mapping(cls, raw_steers: object) -> object:
        """Normalize member keys in `steers` / `queued_steers`."""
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
        return normalize_watchdog_member_key(raw_target) or None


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
            f"Completed Watchdog check-ins: {ckpt.review_number} (posture=`{ckpt.horizon_mode}`)."
        ]
        if ckpt.last_heartbeat_summary:
            lines.append(f"Latest check-in pulse: {ckpt.last_heartbeat_summary}")
        if ckpt.expected_delta_evidence:
            lines.append(f"Latest expected physical delta: {ckpt.expected_delta_evidence}")
        if ckpt.observed_node_ids:
            lines.append(
                f"Previously observed candidate nodes: {', '.join(f'#{nid}' for nid in ckpt.observed_node_ids)}."
            )
        for rec in ckpt.pending_interventions:
            lines.append(
                f"Open intervention from check-in #{rec.review_number}: `{rec.action}` on "
                f"`{rec.target}` ({rec.directive_summary})."
            )
        if policy_summary := format_active_wake_policy_summary(
            ckpt.wake_policy, snoozed_member_steps=ckpt.snoozed_member_steps
        ):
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

        has_policy_update = any(
            v is not None
            for v in (
                decision.max_inflight_syntheses,
                decision.min_non_merge_nodes_between_syntheses,
                decision.impasse_restudy_streak,
            )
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

        if decision.steers or decision.queued_steers or decision.kick_target_member is not None:
            alias_map, valid_members = resolve_steerable_target_members(self.workflow)
            allowed = ", ".join(f"`{name}`" for name in valid_members) or "(none active)"

            def resolve_member(field_label: str, raw_key: str) -> str:
                if (canonical := alias_map.get(raw_key)) is None:
                    raise ToolError(
                        f"`{field_label}` target `{raw_key}` is not a preemptable active member of "
                        f"the monitored session. Valid preemptable members: {allowed}."
                    )
                return canonical

            decision = decision.model_copy(
                update={
                    "steers": {resolve_member("steers", k): v for k, v in decision.steers.items()},
                    "queued_steers": {
                        resolve_member("queued_steers", k): v
                        for k, v in decision.queued_steers.items()
                    },
                    "kick_target_member": (
                        resolve_member("kick_target_member", decision.kick_target_member)
                        if decision.kick_target_member is not None
                        else None
                    ),
                }
            )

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
                    "`demote_mature_node_ids`, `role_quotas`, or exploration cadence overrides."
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
            norm_snooze = list(
                dict.fromkeys(
                    resolved
                    for m in decision.wake_policy.snooze_members_until_step_change
                    if m and (resolved := all_aliases.get(m, m)) not in excluded
                )
            )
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
        and not workflow.attached_close_event.is_set()
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        await workflow.sync_from_attached_parent()
        target_dir = workflow.resolve_target_session_dir()
        if target_dir is None or not target_dir.is_dir():
            return

        pre_wait_watermarks = workflow.checkpoint.snapshot_watermarks()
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
            standards = [
                str(p) for p in resolve_principle_paths(("oversight", "eval", "code_style"))
            ]
            reanchor_paths = [
                str(intent_path if intent_exists else raw_task_decl_path),
                *([str(local_intent_path)] if local_intent_path is not None else []),
                *inner_intent_paths,
                *standards,
            ]

            def load_target_snapshot(
                session_root: Path = target_dir,
            ) -> tuple[list[dict[str, object]], list[ExplorationItem]]:
                return read_agent_state_rows(session_root), read_pool_items_safe(session_root)

            target_state_rows, target_items = await asyncio.to_thread(load_target_snapshot)
            header_lead_ws = _resolve_lead_workspace(target_items)
            intervention_followups, still_open_interventions = reconcile_pending_interventions(
                workflow.checkpoint.pending_interventions,
                pulses=pulses,
                agent_state_rows=target_state_rows,
                items=target_items,
            )
            current_tree_digest, current_file_digests = await asyncio.to_thread(
                compute_session_tree_review_digest,
                target_dir,
                workspace_path=header_lead_ws,
            )
            prior_file_digests = workflow.checkpoint.last_reviewed_file_digests
            changed_since = sorted(
                k for k, d in current_file_digests.items() if prior_file_digests.get(k) != d
            )
            deleted_since = sorted(
                f"{k} (removed)" for k in prior_file_digests if k not in current_file_digests
            )
            review_tree_delta = {
                "tree_digest": current_tree_digest,
                "prior_tree_digest": workflow.checkpoint.last_reviewed_tree_digest,
                "changed_files": [*changed_since, *deleted_since],
                "unchanged_count": max(0, len(current_file_digests) - len(changed_since)),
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
                    if isinstance(raw_parent_spend := parent_spend_fn(), Mapping):
                        combined_spend = dict(raw_parent_spend)

            compacted_now = auditor.reanchor_due
            replenish_principles = should_replenish_full_principles(
                turn_index=rev_num,
                compacted=compacted_now,
                stage_inflection=any(
                    tok in reason for reason in wake_reasons for tok in _INFLECTION_WAKE_TOKENS
                ),
            )
            active_policy_txt = format_active_wake_policy_summary(
                workflow.checkpoint.wake_policy,
                snoozed_member_steps=workflow.checkpoint.snoozed_member_steps,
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
                    "intervention_followups": intervention_followups,
                    "principle_paths": standards,
                    "principle_reanchor_paths": reanchor_paths,
                    "compaction_reanchor_due": compacted_now,
                    "replenish_full_principles": replenish_principles,
                    "telemetry_header": header,
                    "active_wake_policy_summary": active_policy_txt,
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
                f"- Active wake policy: {active_policy_txt or 'default'}",
            ]
            if workflow.checkpoint.expected_delta_evidence:
                watchdog_register_lines.append(
                    f"- Prior expected physical delta: {workflow.checkpoint.expected_delta_evidence}"
                )
            if workflow.checkpoint.last_heartbeat_summary:
                watchdog_register_lines.append(
                    f"- Last check-in summary: {workflow.checkpoint.last_heartbeat_summary}"
                )
            watchdog_register_lines.extend(f"- {line}" for line in intervention_followups)
            outbound_prompt = append_working_register_reminder(
                merge_prompts([user_hdr, review_body]),
                workflow.session_directory,
                active_step="watchdog_review",
                active_member=auditor.get_full_name(),
                compaction_events=auditor.observed_compaction_events,
                compaction_reanchor_due=compacted_now,
                dynamic_sections=(
                    (
                        "Watchdog Continuity, Wake Policy & Intervention Follow-Through",
                        watchdog_register_lines,
                    ),
                ),
                active_workspace=header_lead_ws,
                default_topics=("oversight", "eval", "code_style"),
                items=target_items,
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

            decision = auditor.pending_decision
            await apply_watchdog_decision(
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
            new_interventions = capture_applied_interventions(
                action=decision.action,
                steers=decision.steers,
                queued_steers=decision.queued_steers,
                kick_target_member=decision.kick_target_member,
                summary=decision.summary,
                invalidate_node_ids=decision.invalidate_node_ids,
                demote_mature_node_ids=decision.demote_mature_node_ids,
                role_quotas=decision.role_quotas,
                intent_ambiguity_notice=decision.intent_ambiguity_notice,
                pulses=pulses,
                agent_state_rows=target_state_rows,
                review_number=rev_num,
            )
            workflow.checkpoint.pending_interventions = [
                *still_open_interventions,
                *new_interventions,
            ][-6:]
            decision_applied = True
            if dispatched_feedback and workflow.checkpoint.pending_feedback:
                current_fb = workflow.checkpoint.pending_feedback.strip()
                clean_disp = dispatched_feedback.strip()
                if current_fb == clean_disp:
                    workflow.checkpoint.pending_feedback = None
                elif current_fb.startswith(clean_disp):
                    workflow.checkpoint.pending_feedback = (
                        current_fb[len(clean_disp) :].strip() or None
                    )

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
                for k in ("exploring_nodes", "queued_for_experiment_nodes", "experimenting_nodes")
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
            intervened_targets = [
                *(list(decision.steers) if decision.action == "preempt_steer" else []),
                *([decision.kick_target_member] if decision.kick_target_member else []),
            ]
            workflow.checkpoint.update_snoozed_member_steps(
                next_policy=decision.wake_policy,
                pulses=pulses,
                intervened_targets=intervened_targets,
            )
            workflow.checkpoint.next_check_after_seconds = resolved_horizon
            workflow.checkpoint.next_check_at_epoch = (
                now_wall + float(resolved_horizon)
                if resolved_horizon is not None and resolved_horizon > 0
                else None
            )
            workflow.checkpoint.expected_delta_evidence = decision.expected_delta_evidence.strip()
            workflow.checkpoint.horizon_mode = decision.horizon_mode
            workflow.checkpoint.last_checkin_metrics = metrics_now
            workflow.checkpoint.initial_checkin_done = True
            workflow.checkpoint.prior_due_reason = ", ".join(wake_reasons)
            workflow.checkpoint.last_reviewed_tree_digest = current_tree_digest
            workflow.checkpoint.last_reviewed_file_digests = current_file_digests
            workflow.save_checkpoint()
        finally:
            if not decision_applied and not suppress_watermark_rollback:
                workflow.checkpoint.restore_watermarks(pre_wait_watermarks)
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
    """Sleep at 0 LLM tokens until a causal milestone, hard pulse anomaly, or dynamic check-in."""
    parent = workflow.attached_parent
    pulse_monitor = workflow.target_monitor.pulse_monitor
    session_key = str(target_dir.resolve())
    initial_pulses = await asyncio.to_thread(pulse_monitor.sample_session, target_dir)
    pulse_monitor.seed_baseline(session_key, initial_pulses)
    seeded_inner_keys: set[str] = set()
    if (initial_inner_dir := workflow.resolve_managed_inner_session_dir(target_dir)) is not None:
        inner_key = str(initial_inner_dir.resolve())
        inner_init_pulses = await asyncio.to_thread(pulse_monitor.sample_session, initial_inner_dir)
        pulse_monitor.seed_baseline(inner_key, inner_init_pulses)
        seeded_inner_keys.add(inner_key)
    target_reset_origins = (
        await asyncio.to_thread(resolve_target_reset_origin_steps, workflow, target_dir)
        if parent is None
        else frozenset()
    )

    while (
        not workflow.shutting_down
        and not workflow.attached_close_event.is_set()
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        if parent is not None and (
            workflow.attached_close_event.is_set()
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

        pulses = await asyncio.to_thread(pulse_monitor.sample_session, target_dir)
        state_rows = read_agent_state_rows(target_dir)
        items: list[ExplorationItem] = []
        hardware_settled_candidates: list[ExplorationItem] = []
        target_blocker = ""
        if (target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
            with suppress(OSError, ValueError, sqlite3.Error):
                items, target_progress = ExplorationPool(target_dir, read_only=True).read_progress()
                target_blocker = (target_progress.experiment_blocker or "").strip()

        for explicit_reason in incoming_explicit:
            cleaned = explicit_reason.strip()
            if not cleaned:
                continue
            is_urgent = cleaned in urgent_explicit or "all_explorer_slots_parked" in cleaned
            if cleaned == "operator_intent_updated":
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
            if (
                policy.wake_on_intent_update
                and "operator_intent_updated" in ckpt.deferred_wake_reasons
            ):
                ckpt.deferred_wake_reasons.remove("operator_intent_updated")
                reasons.append("operator_intent_updated")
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
        if (
            target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
        ).is_file():
            reasons.append("outer_rsi_causal_watchdog_reset")

        inner_dir = workflow.resolve_managed_inner_session_dir(target_dir)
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

        # Priority-0 evaluation throughput & idle-unit gap circuit breakers (never muted by quiet window).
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
                    ckpt.unsnooze_role_members(pulses, "Experimenter")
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

        # Cold-start foundation events coalesced into `#0` settlement.
        shared_dir = target_dir / SHARED_DIR_NAME
        if not ckpt.seen_target_profile_ready and (shared_dir / "target_profile.md").is_file():
            ckpt.seen_target_profile_ready = True
            if "cold_start_target_profile_ready" not in ckpt.deferred_wake_reasons:
                ckpt.deferred_wake_reasons.append("cold_start_target_profile_ready")
        if (
            not ckpt.seen_experiment_runbook_ready
            and (shared_dir / "experiment_runbook.md").is_file()
        ):
            ckpt.seen_experiment_runbook_ready = True
            if "cold_start_experiment_runbook_ready" not in ckpt.deferred_wake_reasons:
                ckpt.deferred_wake_reasons.append("cold_start_experiment_runbook_ready")

        if not ckpt.seen_baseline_settled and any(
            it.exploration_id == BASELINE_ID and it.status in ("mature", "retired") for it in items
        ):
            ckpt.seen_baseline_settled = True
            reasons.append("baseline_settled")

        # Target pool settlements and anomaly streaks.
        if items:
            target_slots = read_active_explorer_slot_count(target_dir)
            hardware_settled_candidates = [
                it
                for it in items
                if it.exploration_id != BASELINE_ID
                and it.status in ("mature", "retired", "rejected")
                and (inner_dir is not None or not is_zero_hardware_local_retirement(it))
            ]
            settled_delta = len(hardware_settled_candidates) - ckpt.seen_settled_candidate_count
            effective_batch = (
                max(policy.settle_batch_size, 2)
                if target_slots >= 6
                else max(1, policy.settle_batch_size)
            )
            if settled_delta >= effective_batch and not in_quiet_window:
                newly_settled = hardware_settled_candidates[ckpt.seen_settled_candidate_count :]
                ckpt.seen_settled_candidate_count = len(hardware_settled_candidates)
                settled_tags = ",".join(
                    f"#{it.exploration_id}:{it.status}" for it in newly_settled if it.exploration_id
                )
                reasons.append(f"candidate_nodes_settled({settled_tags})")

        reasons.extend(
            ckpt.evaluate_pool_anomaly_streaks(
                target_dir,
                items,
                blocker=target_blocker,
                stall_step=stall_threshold,
                base_stall_floor=stall_threshold,
                check_closed_door=(inner_dir is None),
                inner=False,
            )
        )

        # Layer-2 (`rsi-default`) managed inner session supervision.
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
                and ckpt.seen_inner_watchdog_stopped_state != inner_wd_state
            ):
                ckpt.seen_inner_watchdog_stopped_state = inner_wd_state
                reasons.append(f"inner_session({inner_dir.name}): inner_watchdog_{inner_wd_state}")
            elif inner_has_own_watchdog:
                ckpt.seen_inner_watchdog_stopped_state = ""

            if not inner_has_own_watchdog:
                inner_key = str(inner_dir.resolve())
                inner_pulses = await asyncio.to_thread(pulse_monitor.sample_session, inner_dir)
                if inner_key not in seeded_inner_keys:
                    pulse_monitor.seed_baseline(inner_key, inner_pulses)
                    seeded_inner_keys.add(inner_key)
                else:
                    inner_suppressed = ckpt.resolve_suppressed_routine_members(
                        inner_pulses,
                        in_quiet_window=in_quiet_window,
                    )
                    reasons.extend(
                        f"inner_session({inner_dir.name}): {sig}"
                        for sig in pulse_monitor.evaluate_wakeup_signals(
                            inner_key,
                            inner_pulses,
                            criteria=effective_criteria,
                            suppress_routine_members=inner_suppressed,
                        )
                    )

            if (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
                with suppress(OSError, ValueError, sqlite3.Error):
                    inner_items, inner_progress = ExplorationPool(
                        inner_dir, read_only=True
                    ).read_progress()
                    reasons.extend(
                        ckpt.evaluate_pool_anomaly_streaks(
                            inner_dir,
                            inner_items,
                            blocker=(inner_progress.experiment_blocker or "").strip(),
                            stall_step=stall_threshold * 2
                            if inner_has_own_watchdog
                            else stall_threshold,
                            base_stall_floor=stall_threshold,
                            zero_hw_multiplier=2 if inner_has_own_watchdog else 1,
                            inner=True,
                        )
                    )

        # Dynamic expected check-in horizon.
        if (
            inner_has_own_watchdog
            and parent is None
            and (target_snap := workflow.target_monitor.snapshot(str(target_dir))) is not None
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
            if urgent_explicit:
                ckpt.pending_urgent_wake_reasons = sorted(urgent_explicit & set(reasons))
            if len(hardware_settled_candidates) > ckpt.seen_settled_candidate_count:
                newly_settled = hardware_settled_candidates[ckpt.seen_settled_candidate_count :]
                ckpt.seen_settled_candidate_count = len(hardware_settled_candidates)
                if settled_tags := ",".join(
                    f"#{it.exploration_id}:{it.status}" for it in newly_settled if it.exploration_id
                ):
                    reasons.append(f"candidate_nodes_settled({settled_tags})")
            if ckpt.deferred_wake_reasons:
                reasons.extend(ckpt.deferred_wake_reasons)
                ckpt.deferred_wake_reasons.clear()
            return list(dict.fromkeys(reasons)), pulses

        if parent is None:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            if not isinstance(rec, dict) or rec.get("state") != WorkflowState.RUNNING.value:
                return ["standalone_reference_inspection"], pulses

        wait_events = [
            workflow.attached_close_event.wait(),
            workflow.stop_requested.wait(),
            workflow.operator_interrupt.wait(),
        ]
        if parent is not None and isinstance(
            parent_wake := getattr(parent, "watchdog_wake", None), asyncio.Event
        ):
            wait_events.append(parent_wake.wait())
        with suppress(TimeoutError):
            await asyncio.wait_for(
                workflow.wait_for_first_signal(*wait_events),
                timeout=ANOMALY_POLL_SECONDS,
            )
            workflow.operator_interrupt.clear()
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

    if parent is not None and callable(
        consume_faults := getattr(parent, "consume_watchdog_accountability_faults", None)
    ):
        for node_id, rejection_reason in consume_faults(workflow.checkpoint.observed_node_ids):
            reset_reasons.append(f"missed_interception_on_node_#{node_id}")
            faults.append(
                DeadEndAutopsy(
                    attempted_route=f"Previous Watchdog passed in-flight node #{node_id} via `observe`.",
                    physical_falsification=f"Blind Checker rejected #{node_id} for directional/bloat defect: {rejection_reason}",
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
        workflow.checkpoint.reset_for_causal_replacement()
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
                "Judge work by real user outcome per unit time and compute cost: stand on the strongest available open-source floor first, verify that the core mechanism genuinely fires by unpacking real output behavior distributions, and stay in tight tracking posture until training genuinely converges along its trajectory to the expected target level.",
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
        parent.notify_intent_ambiguity(cleaned_ambiguity, source=auditor.get_full_name())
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
    if (
        parent is not None
        and any(
            v is not None
            for v in (
                decision.max_inflight_syntheses,
                decision.min_non_merge_nodes_between_syntheses,
                decision.impasse_restudy_streak,
            )
        )
        and callable(policy_hook := getattr(parent, "apply_watchdog_exploration_policy", None))
    ):
        applied_policy = policy_hook(
            max_inflight_syntheses=decision.max_inflight_syntheses,
            min_non_merge_nodes_between_syntheses=decision.min_non_merge_nodes_between_syntheses,
            impasse_restudy_streak=decision.impasse_restudy_streak,
        )
        if applied_policy:
            applied_meta["exploration_policy"] = applied_policy
            report_lines.append(f"- Exploration cadence policy updated: {applied_policy}")

    steer_hook = getattr(parent, "execute_watchdog_steers", None) if parent is not None else None
    queued_payload = {
        **(dict(decision.steers) if decision.action == "queue_steer" else {}),
        **dict(decision.queued_steers),
    }

    if decision.action == "observe":
        for eid in (eid for p in pulses for eid in p.item_ids if eid and eid != BASELINE_ID):
            if eid not in workflow.checkpoint.observed_node_ids:
                workflow.checkpoint.observed_node_ids.append(eid)

    elif decision.action == "preempt_steer" and callable(steer_hook):
        applied_meta["steered_members"] = await steer_hook(
            decision.steers,
            sender=auditor.get_full_name(),
            preempt=True,
        )
        report_lines.extend(
            f"- Preempt-steered `{target_member}`: {steer_text}"
            for target_member, steer_text in decision.steers.items()
        )

    elif decision.action == "kick_respawn" and parent is not None:
        assert decision.kick_target_member is not None and decision.kick_briefing is not None
        kicked_ok = False
        if callable(kick_hook := getattr(parent, "execute_watchdog_kick", None)):
            kicked_ok = await kick_hook(
                decision.kick_target_member,
                briefing=decision.kick_briefing,
                reason=cleaned_summary,
                requires_restudy=decision.kick_requires_restudy,
                preserve_node=(decision.kick_disposition == "preserve_node"),
                sender=auditor.get_full_name(),
            )
        applied_meta["kicked_member"] = decision.kick_target_member
        applied_meta["kick_disposition"] = decision.kick_disposition
        applied_meta["kick_applied"] = kicked_ok
        report_lines.append(
            f"- Direct `<1s` `kick_and_respawn` on `{decision.kick_target_member}` "
            f"(applied={kicked_ok}, disposition={decision.kick_disposition}, "
            f"reset_to={'STUDY_PRIMARY' if decision.kick_requires_restudy else 'SELECT_DIRECTION'})"
        )

    elif (
        decision.action == "repair_pool"
        and parent is not None
        and callable(repair_hook := getattr(parent, "execute_watchdog_pool_repair", None))
    ):
        repaired = await repair_hook(
            invalidate_node_ids=decision.invalidate_node_ids,
            demote_mature_node_ids=decision.demote_mature_node_ids,
            role_quotas=decision.role_quotas,
            reason=cleaned_summary,
        )
        applied_meta["pool_repair"] = repaired
        report_lines.append(f"- Pool integrity repair: {repaired}")

    if queued_payload and callable(steer_hook):
        applied_meta["queued_steered_members"] = await steer_hook(
            queued_payload,
            sender=auditor.get_full_name(),
            preempt=False,
        )
        report_lines.extend(
            f"- Queued step-boundary note for `{target_member}`: {steer_text}"
            for target_member, steer_text in queued_payload.items()
        )

    is_intervention = (
        decision.action != "observe"
        or bool(queued_payload)
        or bool(cleaned_ambiguity)
        or bool(cleaned_graduation)
        or bool(applied_policy)
    )
    if not (parent is None or is_intervention or bool(cleaned_summary) or bool(cleaned_check)):
        return applied_meta

    def publish_report_sync() -> Path:
        report_root = target_dir if parent is not None else workflow.session_directory
        reports = WatchdogReports(report_root)
        report_num = reports.next_available_review_number(auditor.agent_name, review_number)
        draft_path = reports.start_review(auditor.agent_name, report_num)
        header_lines = [f"# Watchdog Review #{report_num} (`{decision.action}`)", ""]
        if cleaned_summary:
            header_lines.append(f"- Diagnosis: {cleaned_summary}")
        if cleaned_check:
            header_lines.append(f"- Self & peer check: {cleaned_check}")
        header_lines.append(
            "- Inspected primary files: " + ", ".join(f"`{p}`" for p in decision.inspected_paths)
        )
        if decision.stated_principles:
            header_lines.append("- Applied principles:")
            header_lines.extend(f"  - {p}" for p in decision.stated_principles)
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


# ------------------------------------------------------------------
# Target-session definition, member-alias, and horizon helpers
# ------------------------------------------------------------------


def _resolve_lead_workspace(items: Sequence[ExplorationItem]) -> Path | None:
    """Resolve the active or latest `mature` candidate workspace directory (or `#0` fallback)."""
    lead_candidate = next(
        (
            it
            for it in reversed(items)
            if it.exploration_id != BASELINE_ID
            and it.status in ("mature", "exploring", "queued_for_experiment", "experimenting")
            and it.code_workspace_path
            and Path(it.code_workspace_path).is_dir()
        ),
        next((it for it in items if it.exploration_id == BASELINE_ID), None),
    )
    return (
        Path(lead_candidate.code_workspace_path)
        if lead_candidate is not None and lead_candidate.code_workspace_path
        else None
    )


def resolve_target_workflow_definition(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path | None,
) -> object | None:
    """Return `workflow.attached_parent` or the target session's loaded workflow class."""
    if workflow.attached_parent is not None:
        return workflow.attached_parent
    if target_dir is None or not target_dir.is_dir():
        return None
    if not (saved_name := WorkflowRunner.infer_saved_workflow_name(target_dir)):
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
    declared = getattr(target_definition, "watchdog_preemptable_role_names", frozenset())
    return (
        frozenset(str(role) for role in declared)
        if isinstance(declared, frozenset | set)
        else frozenset()
    )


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


def resolve_steerable_target_members(
    workflow: SidecarWatchdogWorkflow,
) -> tuple[dict[str, str], list[str]]:
    """Return `(alias_to_canonical_member, sorted_canonical_members)` for preemptable active members."""
    alias_map: dict[str, str] = {}
    canonical_names: list[str] = []
    parent = workflow.attached_parent
    target_dir = workflow.resolve_target_session_dir()
    preemptable_roles = resolve_preemptable_target_roles(workflow, target_dir)

    def register_member(full_name: str, short_name: str) -> None:
        if full_name not in canonical_names:
            canonical_names.append(full_name)
        alias_map[full_name] = full_name
        alias_map.setdefault(short_name, full_name)

    if parent is not None:
        for member in (
            *tuple(parent.agent_scheduler.active_agents),
            *tuple(parent.agent_scheduler.dormant_agents),
        ):
            if (
                not member.agent_runtime.closed
                and member.state not in (AgentState.RETIRED, AgentState.FAILED)
                and member.role_name in preemptable_roles
            ):
                register_member(member.get_full_name(), member.agent_name)
        raw_slots = getattr(getattr(parent, "explorers", None), "slots", None)
        if "Explorer" in preemptable_roles and isinstance(raw_slots, Sequence):
            for slot in raw_slots:
                if (
                    getattr(slot, "agent", None) is None
                    and getattr(slot, "active_item_id", None) is not None
                ):
                    slot_idx = int(getattr(slot, "slot_index", 0))
                    short_name = str(
                        getattr(slot, "saved_agent_name", None) or f"explorer-{slot_idx + 1}"
                    )
                    register_member(f"explorers/{short_name}", short_name)
    elif target_dir is not None and target_dir.is_dir():
        for row in read_agent_state_rows(target_dir):
            role = str(row.get("role") or "").strip()
            state = str(row.get("state") or "").strip().lower()
            full_name = str(row.get("member") or "").strip()
            if full_name and role in preemptable_roles and state not in ("retired", "failed"):
                register_member(full_name, full_name.rsplit("/", 1)[-1])

    canonical_names.sort()
    return alias_map, canonical_names


def _resolve_known_target_member_aliases(workflow: SidecarWatchdogWorkflow) -> dict[str, str]:
    """Map full and short member names across the monitored target session to `<workgroup>/<agent>`."""
    aliases, _ = resolve_steerable_target_members(workflow)
    target_dir = workflow.resolve_target_session_dir()
    if target_dir is not None and target_dir.is_dir():
        for row in read_agent_state_rows(target_dir):
            if full_name := str(row.get("member") or "").strip():
                aliases.setdefault(full_name, full_name)
                aliases.setdefault(full_name.rsplit("/", 1)[-1], full_name)
    return aliases


def derive_watchdog_checkin_horizon_seconds(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    inner_dir: Path | None = None,
    fallback_elapsed_seconds: float = 0.0,
) -> int | None:
    """Derive a bounded fallback check-in interval from active experiment leases, node p50, or turn pacing."""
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
    rev_num, _ = task_state.read_latest_task_revision_with_number(resolved_root)
    if (
        rev_num > 0
        and (
            cand := resolved_root
            / WorkflowConfig.RUNTIME_DIR_NAME
            / "task"
            / f"revision_{rev_num}.json"
        ).is_file()
    ):
        return cand.resolve()
    if (revs_dir := resolved_root / "revisions").is_dir():
        numbered = [
            (int(stem), entry.resolve())
            for entry in revs_dir.glob("revision_*.json")
            if entry.is_file() and (stem := entry.stem.removeprefix("revision_")).isdigit()
        ]
        if numbered:
            return max(numbered, key=lambda pair: pair[0])[1]
    for fallback in (
        resolved_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "source_task.md",
        resolved_root / "task.json",
    ):
        if fallback.is_file():
            return fallback.resolve()
    return None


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
