# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, `submit_watchdog_audit` MCP contract, and target-member resolution for `sidecar-watchdog`."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError, field_validator

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage.store import resolve_canonical_member_target
from forersi.config import AgentConfig, WorkflowConfig
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import task_state
from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
)
from forersi.workflow_runtimes.exploration_pool.lead_tools import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.exploration_pool.task_submission import (
    SubmissionFileInput,
    TaskSubmissionInput,
)
from forersi.workflow_runtimes.handoffs.briefing import Turn1Briefing
from forersi.workflow_runtimes.monitoring.activity_pulse import read_agent_state_rows
from forersi.workflow_runtimes.monitoring.session_monitor import (
    filter_non_report_primary_paths,
    resolve_inspected_primary_path,
)
from forersi.workflow_runtimes.runtime.loader import load_workflow_class
from forersi.workflow_runtimes.runtime.session_records import infer_saved_workflow_name
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workgroup import Workgroup

from .checkpoint import (
    WatchdogWakePolicy,
    format_active_wake_policy_summary,
    normalize_watchdog_member_key,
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

_HORIZON_MODE_DESCRIPTION = (
    "Top-level check-in posture (`'normal'`, `'tight'`, or `'relaxed'`). "
    "Pass at top level on `submit_watchdog_audit`, never inside `wake_policy`."
)
_WAKE_POLICY_DESCRIPTION = (
    "Optional nested wake-policy object (`min_quiet_seconds`, `settle_batch_size`, "
    "`focus_members`, `snooze_members_until_step_change`, `unsnooze_members`, etc.; "
    "excludes top-level `horizon_mode`)."
)

__all__ = [
    "AuditorAgent",
    "CoordinatorAgent",
    "WatchdogActionKind",
    "WatchdogDecision",
    "WatchdogHorizonMode",
    "WatchdogKickDisposition",
    "WatchdogRoleQuota",
    "WatchdogSteer",
    "resolve_known_target_member_aliases",
    "resolve_preemptable_target_roles",
    "resolve_steerable_target_members",
    "resolve_target_task_declaration_path",
    "resolve_target_workflow_definition",
]


class WatchdogSteer(BaseModel):
    """Structured member steering entry avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    target: SingleLineText = Field(
        description="Target `<workgroup>/<agent>` (or `<agent>`) logical seat."
    )
    message: RequiredText = Field(
        description=(
            "Principle-based guidance stating only goal horizon, violated causal principle, and "
            "objective firsthand facts or defects (never specific paper IDs, algorithm micro-parameters, "
            "code patch recipes, or shell/probe commands)."
        )
    )

    @field_validator("target", mode="before")
    @classmethod
    def normalize_target_member(cls, raw_target: object) -> object:
        """Normalize `target` by stripping outer whitespace, quotes, and backticks."""
        if not isinstance(raw_target, str):
            return raw_target
        clean_target = normalize_watchdog_member_key(raw_target)
        if not clean_target:
            raise ValueError("`target` member key cannot be empty.")
        return clean_target


class WatchdogRoleQuota(BaseModel):
    """Structured role-quota override entry avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    role: SingleLineText = Field(
        description="Target role name (e.g. `Explorer`, `Experimenter`, `Checker`, `Knowledge`)."
    )
    quota: NonNegativeInt | Literal["unlimited"] = Field(
        description="Non-negative integer slot quota or `'unlimited'`."
    )


class WatchdogDecision(BaseModel):
    """Single-step Priority-0 oversight verdict submitted via `submit_watchdog_audit`."""

    model_config = ConfigDict(extra="forbid")

    action: WatchdogActionKind
    inspected_paths: list[RequiredText] = Field(
        min_length=1,
        description=(
            "Firsthand on-disk files read on this turn (complete workspace modules, raw `artifacts/` "
            "and execution logs, `shared/` probes, and `workflow_runtimes/standards/` guides)."
        ),
    )
    summary: str = Field(
        default="",
        description=(
            "Optional diagnosis report text. Leave empty (`''`) on routine healthy `observe` "
            "check-ins so no redundant `watchdog/` file is published; populate selectively on "
            "`observe` only for notable strategic milestones, and populate whenever issuing an "
            "intervention or running in standalone `--reference` forensic mode."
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
    steers: list[WatchdogSteer] = Field(
        default_factory=list,
        description=(
            "List of `{target, message}` entries delivering direct, principle-based feedback "
            "(goal horizon, causal principle, and objective facts or defects; never specific paper IDs, "
            "algorithm micro-parameters, code patch recipes, or shell/probe commands)."
        ),
    )
    queued_steers: list[WatchdogSteer] = Field(
        default_factory=list,
        description=(
            "List of `{target, message}` non-interrupting notes queued into each target's inbox "
            "for the next step boundary (goal, principle, and objective evidence; leave literature "
            "selection, parameter design, and implementation to the worker; avoid stacking onto "
            "already-unread queued notes when a seat is blocked)."
        ),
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
    role_quotas: list[WatchdogRoleQuota] = Field(
        default_factory=list,
        description="List of `{role, quota}` overrides for `action='repair_pool'`.",
    )
    max_inflight_syntheses: int | None = Field(default=None, ge=0)
    min_non_merge_nodes_between_syntheses: int | None = Field(default=None, ge=0)
    impasse_restudy_streak: int | None = Field(default=None, ge=1)
    knowledge_curation_interval: int | None = Field(default=None, ge=0)
    watchdog_reflection_interval: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional live override for full-owner strategic reflection cadence (every N check-ins, "
            "default `5`; pass `0` to disable periodic reflection while keeping incremental check-ins)."
        ),
    )
    flush_knowledge_curation: bool = Field(
        default=False,
        description=(
            "Trigger an immediate `sidecar-knowledge-live` curation batch. Restrain when combined "
            "sidecar spend is already elevated while primary goals stall or recent cards remain untested."
        ),
    )
    knowledge_scout_focus: str | None = Field(
        default=None,
        description=(
            "Optional bounded technical blind-spot focus for `sidecar-knowledge-live` (`knowledge-1`) "
            "to scout asynchronously via primary full-text docs/papers/cloned repos and a `<15s` local probe. "
            "Restrain duplicate dispatches when sidecar spend is already high relative to execution progress."
        ),
    )
    next_check_after_seconds: int | None = Field(default=None, ge=1)
    expected_delta_evidence: str = Field(default="")
    horizon_mode: WatchdogHorizonMode = Field(
        default="normal",
        description=_HORIZON_MODE_DESCRIPTION,
    )
    wake_policy: WatchdogWakePolicy | None = Field(
        default=None,
        description=_WAKE_POLICY_DESCRIPTION,
    )

    def steers_map(self) -> dict[str, str]:
        """Return `{target: message}` for `steers`, coalescing duplicate targets in order."""
        return {entry.target: entry.message for entry in self.steers}

    def queued_steers_map(self) -> dict[str, str]:
        """Return `{target: message}` for `queued_steers`, coalescing duplicate targets in order."""
        return {entry.target: entry.message for entry in self.queued_steers}

    def role_quotas_map(self) -> dict[str, int | Literal["unlimited"]]:
        """Return `{role: quota}` for `role_quotas`."""
        return {entry.role: entry.quota for entry in self.role_quotas}

    @field_validator("kick_target_member", mode="before")
    @classmethod
    def normalize_kick_target(cls, raw_target: object) -> object:
        """Normalize `kick_target_member` by stripping outer whitespace, quotes, and backticks."""
        if raw_target is None or not isinstance(raw_target, str):
            return raw_target
        return normalize_watchdog_member_key(raw_target) or None

    @field_validator("knowledge_scout_focus", mode="before")
    @classmethod
    def normalize_knowledge_scout_focus(cls, raw_focus: object) -> object:
        """Collapse whitespace on `knowledge_scout_focus` and turn blank strings into `None`."""
        if raw_focus is None or not isinstance(raw_focus, str):
            return raw_focus
        return " ".join(raw_focus.strip().split()) or None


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
        urgent: bool = False,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator oversight focus note to `Watchdog` (queued by default; set `urgent=True` to preempt)."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            urgent=urgent,
            workflow=workflow,
        )


class AuditorAgent(BaseAgent):
    """Zero-idle-token Priority-0 work-logic supervisor (`Watchdog`)."""

    role_name = "Watchdog"
    activity_kind = "oversight"
    workspace_permission = "read_only"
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

    system_template_dir = "auditor"

    def extra_system_prompt_context(self) -> dict[str, object]:
        return {"standalone_readonly_mode": self.workflow.attached_parent is None}

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Include live review cadence and expected physical delta across lossless context rotations."""
        ckpt = self.workflow.checkpoint
        refl_interval = self.workflow.effective_watchdog_reflection_interval()
        refl_lbl = f"every {refl_interval}" if refl_interval > 0 else "disabled"
        lines = [
            f"Completed Watchdog check-ins: {ckpt.review_number} "
            f"(posture=`{ckpt.horizon_mode}`, owner reflection={refl_lbl})."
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
        steers: list[WatchdogSteer] | None = None,
        queued_steers: list[WatchdogSteer] | None = None,
        kick_target_member: str | None = None,
        kick_requires_restudy: bool = False,
        kick_disposition: WatchdogKickDisposition = "reset_and_retire",
        kick_briefing: Turn1Briefing | None = None,
        intent_ambiguity_notice: str | None = None,
        upstream_graduation_note: str | None = None,
        invalidate_node_ids: list[str] | None = None,
        demote_mature_node_ids: list[str] | None = None,
        role_quotas: list[WatchdogRoleQuota] | None = None,
        max_inflight_syntheses: int | None = None,
        min_non_merge_nodes_between_syntheses: int | None = None,
        impasse_restudy_streak: int | None = None,
        knowledge_curation_interval: int | None = None,
        watchdog_reflection_interval: int | None = None,
        flush_knowledge_curation: bool = False,
        knowledge_scout_focus: str | None = None,
        next_check_after_seconds: int | None = None,
        expected_delta_evidence: str = "",
        horizon_mode: Annotated[
            WatchdogHorizonMode,
            Field(description=_HORIZON_MODE_DESCRIPTION),
        ] = "normal",
        wake_policy: Annotated[
            WatchdogWakePolicy | None,
            Field(description=_WAKE_POLICY_DESCRIPTION),
        ] = None,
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
                steers=steers or [],
                queued_steers=queued_steers or [],
                kick_target_member=kick_target_member,
                kick_requires_restudy=kick_requires_restudy,
                kick_disposition=kick_disposition,
                kick_briefing=kick_briefing,
                intent_ambiguity_notice=intent_ambiguity_notice,
                upstream_graduation_note=upstream_graduation_note,
                invalidate_node_ids=invalidate_node_ids or [],
                demote_mature_node_ids=demote_mature_node_ids or [],
                role_quotas=role_quotas or [],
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
                knowledge_curation_interval=(
                    int(knowledge_curation_interval)
                    if knowledge_curation_interval is not None
                    else None
                ),
                watchdog_reflection_interval=(
                    int(watchdog_reflection_interval)
                    if watchdog_reflection_interval is not None
                    else None
                ),
                flush_knowledge_curation=bool(flush_knowledge_curation),
                knowledge_scout_focus=knowledge_scout_focus,
                next_check_after_seconds=(
                    int(next_check_after_seconds) if next_check_after_seconds is not None else None
                ),
                expected_delta_evidence=expected_delta_evidence,
                horizon_mode=horizon_mode,
                wake_policy=wake_policy,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        target_dir = self.workflow.resolve_target_session_dir()
        inner_dir = (
            self.workflow.resolve_managed_inner_session_dir(target_dir)
            if target_dir is not None and target_dir.is_dir()
            else None
        )
        for raw_path in decision.inspected_paths:
            if (
                resolve_inspected_primary_path(
                    raw_path,
                    session_dirs=(target_dir, inner_dir),
                )
                is None
            ):
                raise ToolError(f"`inspected_paths` entry `{raw_path}` does not exist on disk.")
        if not filter_non_report_primary_paths(decision.inspected_paths):
            raise ToolError(
                "`inspected_paths` must include at least one first-hand primary file (workspace source, "
                "raw `artifacts/` output/log, `shared/` requirements/probe, or `workflow_runtimes/standards/` guide), "
                "never derived `record.md` or `report.md` summaries alone."
            )

        has_policy_update = (
            any(
                v is not None
                for v in (
                    decision.max_inflight_syntheses,
                    decision.min_non_merge_nodes_between_syntheses,
                    decision.impasse_restudy_streak,
                    decision.knowledge_curation_interval,
                    decision.watchdog_reflection_interval,
                )
            )
            or decision.flush_knowledge_curation
            or bool(decision.knowledge_scout_focus)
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

        auto_routed_to_queued: list[str] = []
        if decision.steers or decision.queued_steers or decision.kick_target_member is not None:
            queue_alias_map, queue_members = resolve_steerable_target_members(
                self.workflow,
                require_active_turn=False,
            )
            preempt_alias_map, preempt_members = resolve_steerable_target_members(
                self.workflow,
                require_active_turn=True,
            )
            allowed_queue = ", ".join(f"`{name}`" for name in queue_members) or "(none active)"
            allowed_preempt = (
                ", ".join(f"`{name}`" for name in preempt_members)
                or "(none running an active turn)"
            )

            def resolve_queued_member(field_label: str, raw_key: str) -> str:
                canonical = queue_alias_map.get(raw_key) or resolve_canonical_member_target(
                    raw_key,
                    queue_members,
                )
                if canonical is None:
                    raise ToolError(
                        f"`{field_label}` target `{raw_key}` is not an active logical seat of "
                        f"the monitored session. Valid steerable seats: {allowed_queue}."
                    )
                return canonical

            resolved_steers: list[WatchdogSteer] = []
            resolved_queued_steers: list[WatchdogSteer] = [
                WatchdogSteer(
                    target=resolve_queued_member("queued_steers", entry.target),
                    message=entry.message,
                )
                for entry in decision.queued_steers
            ]

            if decision.action == "preempt_steer":
                queued_by_target: dict[str, int] = {
                    entry.target: idx for idx, entry in enumerate(resolved_queued_steers)
                }
                for entry in decision.steers:
                    preempt_canonical = preempt_alias_map.get(
                        entry.target
                    ) or resolve_canonical_member_target(
                        entry.target,
                        preempt_members,
                    )
                    if preempt_canonical is not None:
                        resolved_steers.append(
                            WatchdogSteer(target=preempt_canonical, message=entry.message)
                        )
                        continue
                    resting_seat = queue_alias_map.get(
                        entry.target
                    ) or resolve_canonical_member_target(
                        entry.target,
                        queue_members,
                    )
                    if resting_seat is not None:
                        auto_routed_to_queued.append(resting_seat)
                        if resting_seat in queued_by_target:
                            existing_idx = queued_by_target[resting_seat]
                            existing_msg = resolved_queued_steers[existing_idx].message
                            if entry.message.strip() not in existing_msg:
                                resolved_queued_steers[existing_idx] = WatchdogSteer(
                                    target=resting_seat,
                                    message=f"{existing_msg}\n\n{entry.message}",
                                )
                        else:
                            queued_by_target[resting_seat] = len(resolved_queued_steers)
                            resolved_queued_steers.append(
                                WatchdogSteer(target=resting_seat, message=entry.message)
                            )
                        continue
                    raise ToolError(
                        f"`steers` target `{entry.target}` is not a preemptable active member of "
                        f"the monitored session. Currently running preemptable members: "
                        f"{allowed_preempt} (all steerable seats: {allowed_queue})."
                    )
            else:
                resolved_steers = [
                    WatchdogSteer(
                        target=resolve_queued_member("steers", entry.target),
                        message=entry.message,
                    )
                    for entry in decision.steers
                ]

            effective_action = decision.action
            if (
                decision.action == "preempt_steer"
                and not resolved_steers
                and auto_routed_to_queued
            ):
                effective_action = "queue_steer"
            if auto_routed_to_queued:
                logger.info(
                    "Auto-routed Watchdog preempt steer(s) to persistent inbox (`queued_steers`) "
                    "for waiting/sleeping seat(s) {} (effective action=`{}`)",
                    list(dict.fromkeys(auto_routed_to_queued)),
                    effective_action,
                )

            decision = decision.model_copy(
                update={
                    "action": effective_action,
                    "steers": resolved_steers,
                    "queued_steers": resolved_queued_steers,
                    "kick_target_member": (
                        resolve_queued_member("kick_target_member", decision.kick_target_member)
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
            parent = self.workflow.attached_parent
            block_reason_fn = (
                getattr(parent, "watchdog_kick_block_reason", None)
                if parent is not None
                else None
            )
            if callable(block_reason_fn) and (
                block_reason := block_reason_fn(decision.kick_target_member)
            ):
                raise ToolError(block_reason)
            is_blind_fn = (
                getattr(parent, "is_member_in_blind_check", None) if parent is not None else None
            )
            if callable(is_blind_fn) and is_blind_fn(decision.kick_target_member):
                raise ToolError(
                    f"`kick_target_member` `{decision.kick_target_member}` is currently "
                    "awaiting `BLIND_CHECK` verification; use `action='queue_steer'` (or "
                    "`action='repair_pool'` if settled measurements are invalid) instead "
                    "of kicking mid-blind-check."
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
            all_aliases = resolve_known_target_member_aliases(self.workflow)
            known_canonical = sorted(set(all_aliases.values()))

            def resolve_policy_member(raw_member: str) -> str:
                return (
                    all_aliases.get(raw_member)
                    or resolve_canonical_member_target(raw_member, known_canonical)
                    or raw_member
                )

            norm_focus = list(
                dict.fromkeys(
                    resolve_policy_member(m) for m in decision.wake_policy.focus_members if m
                )
            )
            norm_unsnooze = list(
                dict.fromkeys(
                    resolve_policy_member(m) for m in decision.wake_policy.unsnooze_members if m
                )
            )
            excluded = set(norm_focus) | set(norm_unsnooze)
            norm_snooze = list(
                dict.fromkeys(
                    resolved
                    for m in decision.wake_policy.snooze_members_until_step_change
                    if m and (resolved := resolve_policy_member(m)) not in excluded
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
        result: dict[str, object] = {"recorded": True, "action": decision.action}
        if auto_routed_to_queued:
            result["auto_routed_to_queued_steers"] = list(dict.fromkeys(auto_routed_to_queued))
        return result


# ------------------------------------------------------------------
# Target-session definition, task-declaration, and member-alias helpers
# ------------------------------------------------------------------


def resolve_target_workflow_definition(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path | None,
) -> object | None:
    """Return `workflow.attached_parent` or the target session's loaded workflow class."""
    if workflow.attached_parent is not None:
        return workflow.attached_parent
    if target_dir is None or not target_dir.is_dir():
        return None
    if not (saved_name := infer_saved_workflow_name(target_dir)):
        return None
    with suppress(Exception):
        return load_workflow_class(saved_name)
    return None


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


def _is_agent_actively_running_turn(member: BaseAgent) -> bool:
    """Return `True` when `member` is executing or dispatching an active workflow turn."""
    return (
        member.state in (AgentState.RUNNING, AgentState.QUEUED)
        or member.is_starting
        or member.agent_runtime.turn_active
        or member.foreground_turn_lock.locked()
    )


def resolve_steerable_target_members(
    workflow: SidecarWatchdogWorkflow,
    *,
    require_active_turn: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Return `(alias_to_canonical_member, sorted_canonical_members)` for steerable target seats.

    When `require_active_turn=True` (`action="preempt_steer"`), restricts results to live
    instantiated members running or dispatching an active turn. When `require_active_turn=False`
    (`queued_steers`, `action="queue_steer"`, and `kick_respawn`), includes 0-token waiting and
    uninstantiated `Explorer`, `Experimenter`, and `LeadCheckerPoolWorkflow` logical seats whose
    queued notices persist in `Workgroup.saved_inboxes` for their next wakeup.
    """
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
        workgroup_members = tuple(
            member for wg in tuple(parent.workgroups.values()) for member in wg.agents.values()
        )
        candidate_agents = tuple(
            dict.fromkeys(
                (
                    *tuple(parent.agent_scheduler.active_agents),
                    *workgroup_members,
                )
            )
        )
        for member in candidate_agents:
            if (
                not member.agent_runtime.closed
                and member.state not in (AgentState.RETIRED, AgentState.FAILED)
                and member.role_name in preemptable_roles
                and (not require_active_turn or _is_agent_actively_running_turn(member))
            ):
                register_member(member.get_full_name(), member.agent_name)

        if not require_active_turn:
            explorers_driver = getattr(parent, "explorers", None)
            exp_slot_names_fn = getattr(explorers_driver, "active_slot_agent_names", None)
            if "Explorer" in preemptable_roles and callable(exp_slot_names_fn):
                for short_name in exp_slot_names_fn():
                    clean_short = str(short_name or "").strip()
                    if clean_short:
                        register_member(f"explorers/{clean_short}", clean_short)

            experiments_table = getattr(parent, "experiments", None)
            experiments_seats = getattr(experiments_table, "seats", None)
            slot_names_fn = getattr(experiments_seats, "active_slot_agent_names", None)
            if "Experimenter" in preemptable_roles and callable(slot_names_fn):
                for short_name in slot_names_fn():
                    clean_short = str(short_name or "").strip()
                    if clean_short:
                        register_member(f"experimenters/{clean_short}", clean_short)

            if isinstance(parent, LeadCheckerPoolWorkflow):
                lead_role = getattr(getattr(parent, "lead_role_cls", None), "role_name", "")
                lead_wg = getattr(parent, "lead_workgroup_name", "")
                if lead_role in preemptable_roles and isinstance(lead_wg, str) and lead_wg:
                    for saved_lead in parent.saved_workgroup_member_names(lead_wg):
                        register_member(f"{lead_wg}/{saved_lead}", saved_lead)
    elif target_dir is not None and target_dir.is_dir():
        for row in read_agent_state_rows(target_dir):
            role = str(row.get("role") or "").strip()
            state = str(row.get("state") or "").strip().lower()
            full_name = str(row.get("member") or "").strip()
            if not full_name or role not in preemptable_roles:
                continue
            if require_active_turn:
                if state in ("running", "queued", "starting"):
                    register_member(full_name, full_name.rsplit("/", 1)[-1])
            elif state not in ("retired", "failed"):
                register_member(full_name, full_name.rsplit("/", 1)[-1])

    canonical_names.sort()
    return alias_map, canonical_names


def resolve_known_target_member_aliases(workflow: SidecarWatchdogWorkflow) -> dict[str, str]:
    """Map full and short member names across the monitored target session to `<workgroup>/<agent>`."""
    aliases, _ = resolve_steerable_target_members(workflow, require_active_turn=False)
    target_dir = workflow.resolve_target_session_dir()
    if target_dir is not None and target_dir.is_dir():
        for row in read_agent_state_rows(target_dir):
            if full_name := str(row.get("member") or "").strip():
                aliases.setdefault(full_name, full_name)
                aliases.setdefault(full_name.rsplit("/", 1)[-1], full_name)
    return aliases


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
