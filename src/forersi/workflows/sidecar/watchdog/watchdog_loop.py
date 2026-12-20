# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-idle-token Priority-0 `AuditorAgent` loop, `<1s` decentralized kick-and-respawn, and causal rotation.

Design invariants:
  1. Zero formalistic periodic wakeups: `Watchdog` never wakes on a fixed timer when a run is
     healthy just to say `observe`. It sleeps at 0 LLM tokens until `InFlightPulseMonitor` fires a
     hard physical anomaly (unprobed edit bloat, repeated tool error streaks, intra-turn compaction,
     or high-token zero-probe drift), consecutive settled candidates stall the frontier, or an
     urgent integrity alert arrives.
  2. Decentralized `<1s` circuit-breaking: when a worker violates Priority-0 work logic (skipping
     primary study, piling wrapper/regex glue, breaking `#0` parity), `Watchdog` calls
     `kick_and_respawn` directly without blocking on `Coordinator`, merging its `Turn1Briefing`
     with the on-disk `shared/operator_intent.md` charter.
  3. Purely causal `Watchdog` self-rotation: zero magic round-count caps; rotated strictly on
     missed-interception joint accountability, outer `rsi-default` replacement, or physical context
     degradation high-water mark.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    BaseAgent,
    ExpectedToolCalls,
)
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.inflight_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.task import TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    operator_intent_file_path,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.telemetry_header import build_zero_prose_telemetry_header
from forersi.workflow_runtimes.turn1_briefing import (
    DeadEndAutopsy,
    Turn1Briefing,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import resolve_principle_paths

if TYPE_CHECKING:
    from .workflow import SidecarWatchdogWorkflow

type WatchdogActionKind = Literal["observe", "preempt_steer", "kick_respawn", "repair_pool"]

WATCHDOG_CAUSAL_RESET_FILENAME = ".watchdog-causal-reset"
FRONTIER_STALL_THRESHOLD = 3
HIGH_SPEND_ZERO_PROBE_TOKENS = 90_000
ANOMALY_POLL_SECONDS = 0.4

__all__ = [
    "WATCHDOG_CAUSAL_RESET_FILENAME",
    "AuditorAgent",
    "CoordinatorAgent",
    "WatchdogActionKind",
    "WatchdogDecision",
    "run_watchdog_loop",
]


class WatchdogDecision(BaseModel):
    """Single-step Priority-0 oversight verdict submitted via `submit_watchdog_audit`."""

    model_config = ConfigDict(extra="forbid")

    action: WatchdogActionKind
    inspected_paths: list[RequiredText] = Field(
        min_length=1,
        description="Existing primary on-disk files inspected before deciding (raw source, artifacts, or lineage DB).",
    )
    summary: RequiredText = Field(
        description="1-2 plain factual sentences stating the Priority-0 diagnosis and causal rationale."
    )
    steers: dict[SingleLineText, RequiredText] = Field(
        default_factory=dict,
        description="For `preempt_steer`: map `<workgroup>/<agent>` to an objective factual update (healthy direction only, zero patch recipes).",
    )
    kick_target_member: SingleLineText | None = Field(
        default=None,
        description="For `kick_respawn`: target `<workgroup>/<agent>` (or short `<agent>`) whose poisoned turn must be killed and respawned clean.",
    )
    kick_requires_restudy: bool = Field(
        default=False,
        description="When `True`, reset the respawned Explorer slot into `STUDY_PRIMARY` instead of `SELECT_DIRECTION`.",
    )
    kick_briefing: Turn1Briefing | None = Field(
        default=None,
        description="For `kick_respawn`: four-section de-poisoned `Turn1Briefing` (principles, verified facts, dead-end autopsy, invariants; zero code blocks).",
    )
    intent_ambiguity_notice: str | None = Field(
        default=None,
        description="Optional non-blocking notice to `Coordinator` ONLY when `shared/operator_intent.md` itself contains a genuine user-intent contradiction.",
    )
    invalidate_node_ids: list[SingleLineText] = Field(default_factory=list)
    demote_mature_node_ids: list[SingleLineText] = Field(default_factory=list)
    role_quotas: dict[SingleLineText, int | Literal["unlimited"]] = Field(default_factory=dict)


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
        async def submit_task(
            task_submission: TaskSubmission, *, workflow: SidecarWatchdogWorkflow
        ) -> dict[str, int]:
            """Submit or update the standalone Watchdog oversight task."""
            return await submit_lead_checker_task(
                task_submission,
                workflow=workflow,
                role_guidance="Allocate `Watchdog` quota >= 1.",
            )

        async def steer_watchdog(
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

        async def resume_workflow(*, workflow: SidecarWatchdogWorkflow) -> dict[str, int]:
            """Resume a paused `sidecar-watchdog` session."""
            rev = await resume_pool_workflow(workflow)
            await workflow.activate_from_coordinator()
            return {"resumed_revision_number": rev.revision_number}

        async def stop_workflow(
            reason: str, finish_task: bool = False, *, workflow: SidecarWatchdogWorkflow
        ) -> dict[str, object]:
            """Pause or stop `sidecar-watchdog`."""
            return stop_pool_workflow(workflow, reason, finish_task=finish_task)

        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(submit_task, steer_watchdog, resume_workflow, stop_workflow),
        )


class AuditorAgent(BaseAgent):
    """Zero-idle-token Priority-0 work-logic supervisor (`Watchdog`)."""

    role_name = "Watchdog"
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
                self.workflow.render_role_prompt("common/system.j2"),
                self.workflow.render_role_prompt(
                    "auditor/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )
        self.update_system_prompt(prompt)

    async def submit_watchdog_audit(
        self,
        action: WatchdogActionKind,
        inspected_paths: list[str],
        summary: str,
        steers: dict[str, str] | None = None,
        kick_target_member: str | None = None,
        kick_requires_restudy: bool = False,
        kick_briefing: Turn1Briefing | None = None,
        intent_ambiguity_notice: str | None = None,
        invalidate_node_ids: list[str] | None = None,
        demote_mature_node_ids: list[str] | None = None,
        role_quotas: dict[str, int | Literal["unlimited"]] | None = None,
    ) -> dict[str, object]:
        """Submit the single-step Priority-0 Watchdog verdict."""
        self.require_tool_submission("submit_watchdog_audit")
        try:
            decision = WatchdogDecision(
                action=action,
                inspected_paths=inspected_paths,
                summary=summary,
                steers=steers or {},
                kick_target_member=kick_target_member,
                kick_requires_restudy=kick_requires_restudy,
                kick_briefing=kick_briefing,
                intent_ambiguity_notice=intent_ambiguity_notice,
                invalidate_node_ids=invalidate_node_ids or [],
                demote_mature_node_ids=demote_mature_node_ids or [],
                role_quotas=role_quotas or {},
            )
        except Exception as error:
            raise ToolError(str(error)) from error

        for raw_path in decision.inspected_paths:
            if not Path(raw_path).expanduser().exists():
                raise ToolError(f"`inspected_paths` entry `{raw_path}` does not exist on disk.")

        if decision.action == "kick_respawn":
            if not decision.kick_target_member or decision.kick_briefing is None:
                raise ToolError(
                    "`action='kick_respawn'` requires both `kick_target_member` and a structured `kick_briefing`."
                )
        elif decision.action == "preempt_steer" and not decision.steers:
            raise ToolError("`action='preempt_steer'` requires at least one entry in `steers`.")
        elif decision.action == "repair_pool" and not (
            decision.invalidate_node_ids or decision.demote_mature_node_ids or decision.role_quotas
        ):
            raise ToolError(
                "`action='repair_pool'` requires `invalidate_node_ids`, `demote_mature_node_ids`, or `role_quotas`."
            )

        self.pending_decision = decision
        return {"recorded": True, "action": decision.action}


def trailing_non_mature_streak(items: Sequence[ExplorationItem]) -> int:
    """Count consecutive settled non-baseline candidate nodes at the tail that failed to reach `mature`."""
    settled = [
        it
        for it in items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    streak = 0
    for item in reversed(settled):
        if item.status == "retired":
            streak += 1
        else:
            break
    return streak


async def wait_for_watchdog_anomaly(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
) -> tuple[list[str], tuple[MemberInFlightPulse, ...]]:
    """Sleep at 0 LLM tokens until a genuine physical anomaly pulse, stall streak, or urgent signal fires."""
    parent = workflow.attached_parent
    pulse_monitor = workflow.target_monitor.pulse_monitor
    session_key = str(target_dir.resolve())
    initial_pulses = await asyncio.to_thread(pulse_monitor.sample_session, target_dir)
    pulse_monitor.seed_baseline(session_key, initial_pulses)
    zero_probe_alerted: set[tuple[str, str]] = set()

    while (
        not workflow.shutting_down
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        if parent is not None and (
            parent.shutting_down or parent.stop_requested.is_set() or parent.task.should_stop
        ):
            return [], ()

        reasons: list[str] = []
        if workflow.checkpoint.pending_wake_reasons:
            reasons.extend(workflow.checkpoint.pending_wake_reasons)
            workflow.checkpoint.pending_wake_reasons.clear()

        if parent is not None:
            consume_fn = getattr(parent, "consume_watchdog_wake_reasons", None)
            if callable(consume_fn):
                reasons.extend(consume_fn())

        reset_marker = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
        if reset_marker.is_file():
            reasons.append("outer_rsi_causal_watchdog_reset")

        pulses = await asyncio.to_thread(pulse_monitor.sample_session, target_dir)
        reasons.extend(pulse_monitor.evaluate_wakeup_signals(session_key, pulses))
        for pulse in pulses:
            tx_key = (pulse.member, pulse.transcript_path or "")
            if (
                pulse.write_calls >= 4
                and pulse.exec_calls == 0
                and pulse.active_tokens >= HIGH_SPEND_ZERO_PROBE_TOKENS
                and tx_key not in zero_probe_alerted
            ):
                zero_probe_alerted.add(tx_key)
                reasons.append(
                    f"inflight_zero_probe_high_spend({pulse.member},tokens={pulse.active_tokens},writes={pulse.write_calls})"
                )

        db_path = target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if db_path.is_file():
            with suppress(Exception):
                items = ExplorationPool(target_dir, read_only=True).list()
                streak = trailing_non_mature_streak(items)
                if streak == 0:
                    workflow.checkpoint.seen_retired_streak_watermark = 0
                elif (
                    streak >= FRONTIER_STALL_THRESHOLD
                    and streak
                    >= workflow.checkpoint.seen_retired_streak_watermark + FRONTIER_STALL_THRESHOLD
                ):
                    workflow.checkpoint.seen_retired_streak_watermark = streak
                    reasons.append(f"frontier_stall_streak(consecutive_retired={streak})")

        if reasons:
            return reasons, pulses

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
        await auditor.reset_conversation()
        briefing = Turn1Briefing(
            kind="kick",
            attribution_categories=("stochastic_worker_drift",),
            clarified_stage_goal=(
                "Enforce Priority-0 first-principles work logic strictly from raw `Zero-Prose Telemetry Header`, "
                "`git diff --numstat`, and raw experiment exit codes without rubber-stamping bloated or unprobed work."
            ),
            applicable_principles=(
                "Check Priority-0 work logic first: primary source study, `<5-15s` discriminating probes, and single-owner clean code.",
                "Never issue patch recipes; use `<1s` `kick_respawn` immediately when a slot's premise or code structure is poisoned.",
            ),
            observed_defect_phenomena=tuple(reset_reasons),
            falsified_dead_ends=tuple(faults),
            invariants_and_acceptance=(
                "Cite verified primary on-disk paths and probe exit statuses before choosing `observe` on an anomaly wakeup.",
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

    await auditor.rotate_conversation_if_needed()


async def apply_watchdog_decision(
    workflow: SidecarWatchdogWorkflow,
    auditor: AuditorAgent,
    decision: WatchdogDecision,
    *,
    target_dir: Path,
    pulses: Sequence[MemberInFlightPulse],
    review_number: int,
) -> dict[str, object]:
    """Execute `WatchdogDecision` directly against the target session and publish `WatchdogReports`."""
    parent = workflow.attached_parent
    report_root = target_dir if parent is not None else workflow.session_directory
    reports = WatchdogReports(report_root)
    draft_path = reports.start_review(auditor.agent_name, review_number)
    report_lines = [
        f"# Watchdog Priority-0 Review #{review_number} (`{decision.action}`)",
        "",
        f"- Summary: {decision.summary}",
        "- Inspected primary files: " + ", ".join(f"`{p}`" for p in decision.inspected_paths),
    ]
    applied_meta: dict[str, object] = {"action": decision.action}

    if decision.intent_ambiguity_notice and parent is not None:
        parent.notify_intent_ambiguity(
            decision.intent_ambiguity_notice,
            source=auditor.get_full_name(),
        )
        report_lines.append(
            f"- Async charter ambiguity notice sent to Coordinator: {decision.intent_ambiguity_notice}"
        )

    if decision.action == "observe":
        active_ids = [eid for p in pulses for eid in p.item_ids if eid and eid != BASELINE_ID]
        for eid in active_ids:
            if eid not in workflow.checkpoint.observed_node_ids:
                workflow.checkpoint.observed_node_ids.append(eid)

    elif decision.action == "preempt_steer" and parent is not None:
        steered_targets: list[str] = []
        steer_hook = getattr(parent, "execute_watchdog_steers", None)
        if callable(steer_hook):
            steered_targets = await steer_hook(
                decision.steers,
                sender=auditor.get_full_name(),
            )
        applied_meta["steered_members"] = steered_targets
        report_lines.append(f"- Preempt-and-steered members: {steered_targets}")

    elif decision.action == "kick_respawn" and parent is not None:
        assert decision.kick_target_member is not None and decision.kick_briefing is not None
        kick_hook = getattr(parent, "execute_watchdog_kick", None)
        kicked_ok = False
        if callable(kick_hook):
            kicked_ok = await kick_hook(
                decision.kick_target_member,
                briefing=decision.kick_briefing,
                reason=decision.summary,
                requires_restudy=decision.kick_requires_restudy,
                sender=auditor.get_full_name(),
            )
        applied_meta["kicked_member"] = decision.kick_target_member
        applied_meta["kick_applied"] = kicked_ok
        report_lines.append(
            f"- Direct `<1s` `kick_and_respawn` on `{decision.kick_target_member}` "
            f"(applied={kicked_ok}, reset_to={'STUDY_PRIMARY' if decision.kick_requires_restudy else 'SELECT_DIRECTION'})"
        )

    elif decision.action == "repair_pool" and parent is not None:
        repair_hook = getattr(parent, "execute_watchdog_pool_repair", None)
        if callable(repair_hook):
            repaired = await repair_hook(
                invalidate_node_ids=decision.invalidate_node_ids,
                demote_mature_node_ids=decision.demote_mature_node_ids,
                role_quotas=decision.role_quotas,
                reason=decision.summary,
            )
            applied_meta["pool_repair"] = repaired
            report_lines.append(f"- Pool integrity repair: {repaired}")

    draft_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    published_path = reports.publish(
        draft_path,
        draft_path,
        is_intervention=(decision.action != "observe"),
    )
    applied_meta["report_path"] = str(published_path)
    return applied_meta


async def run_watchdog_loop(workflow: SidecarWatchdogWorkflow, workspace_id: str) -> None:
    """Drive the zero-idle-token anomaly-triggered `AuditorAgent` supervision loop."""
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

        if workflow.attached_parent is not None:
            record_start = getattr(workflow.attached_parent, "record_watchdog_audit_started", None)
            if callable(record_start):
                record_start()

        auditor = await workflow.ensure_auditor_member(workspace_id)
        await maybe_rotate_watchdog_causally(workflow, auditor, target_dir)

        workflow.checkpoint.review_number += 1
        rev_num = workflow.checkpoint.review_number
        header = build_zero_prose_telemetry_header(
            target_dir,
            pulses=pulses,
            wake_reasons=wake_reasons,
        )
        standards = ", ".join(
            f"`{p}`" for p in resolve_principle_paths(("oversight", "eval", "code_style"))
        )
        review_body = workflow.render_role_prompt(
            "auditor/review.j2",
            {
                "review_number": rev_num,
                "target_session_directory": target_dir,
                "operator_intent_path": operator_intent_file_path(target_dir),
                "wake_reasons": wake_reasons,
                "principle_paths": standards,
                "telemetry_header": header,
            },
        )
        user_hdr = workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": auditor.workgroup.workgroup_name,
                "viewer_member": auditor.get_full_name(),
            },
        )
        auditor.pending_decision = None
        try:
            ok = await auditor.request_submission(
                merge_prompts([user_hdr, review_body]),
                auditor.audit_tools,
                retry_prompt="Call `submit_watchdog_audit(action=..., inspected_paths=[...], summary=...)` now.",
            )
        except AgentKickedTurnError:
            workflow.checkpoint.pending_wake_reasons.extend(wake_reasons)
            workflow.save_checkpoint()
            continue
        except AgentQuotaExhaustedError as quota_error:
            workflow.checkpoint.pending_wake_reasons.extend(wake_reasons)
            if await workflow.failover_exhausted_agent(
                quota_error,
                required_roles=(AuditorAgent,),
            ):
                workflow.save_checkpoint()
                continue
            raise
        if ok and auditor.pending_decision is not None:
            await apply_watchdog_decision(
                workflow,
                auditor,
                auditor.pending_decision,
                target_dir=target_dir,
                pulses=pulses,
                review_number=rev_num,
            )

        if workflow.attached_parent is not None:
            record_done = getattr(workflow.attached_parent, "record_watchdog_audit_completed", None)
            if callable(record_done):
                record_done()
        workflow.save_checkpoint()

        if standalone_one_shot:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            if not isinstance(rec, dict) or rec.get("state") != WorkflowState.RUNNING.value:
                return
