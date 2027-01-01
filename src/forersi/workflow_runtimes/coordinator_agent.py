# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared `BaseCoordinatorAgent` entry agent, task-intake validation, and `operator_intent.md` persistence.

Owns the user-facing `Coordinator` agent class, `--task` startup intake, `TaskSubmission`
normalization/validation/commit, `operator_intent.md` single-truth charter maintenance, and
Coordinator-driven pool resume/stop/rotation helpers for `TaskPoolWorkflow` subclasses.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import sys
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field, ValidationError

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.authentication import (
    default_harness_allocation_model,
    normalize_and_validate_harness_model_effort,
)
from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage.summary import format_usd
from forersi.config import (
    AgentConfig,
    CanonicalHarness,
    ReasoningEffort,
    WorkflowConfig,
    user_pricing_path,
)
from forersi.utils.paths import AGENT_ACCESSIBLE_DIR_MODE, safe_expanduser, write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation, infer_model_family
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.coordinator_loop import (
    CoordinatorStep,
    clear_coordinator_events,
    drain_coordinator_notices,
    write_coordinator_register,
)
from forersi.workflow_runtimes.exploration_pool.task import (
    TaskRevision,
    TaskSubmission,
    check_team_backends_ready,
    find_unpriced_budget_models,
    read_task_budgets,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    CADENCE_CONSTRAINT_FIELDS,
    CADENCE_DEFAULT_VALUES,
    ExplorationCadencePolicy,
    read_latest_task_revision_with_number,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    TURN1_DISK_VERIFICATION_CONTRACT,
    Turn1Briefing,
    VerifiedFact,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentStepSubmissionError,
    extract_quota_errors,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    resolve_session_brief_path,
    split_operator_intent_document,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    read_parent_outer_session_dir,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workgroup import Workgroup

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

OPERATOR_INTENT_STATE_FILENAME = ".operator-intent-revision.json"
_MAX_COORDINATOR_DECISION_LOG_ENTRIES = 64

__all__ = [
    "BaseCoordinatorAgent",
    "SubmissionFileInput",
    "TaskSubmissionInput",
    "build_default_healthy_role_skeleton",
    "bump_operator_intent_revision",
    "commit_coordinator_task_submission",
    "coordinator_transcript_paths",
    "extract_operator_raw_texts",
    "format_operator_steering_directive",
    "format_task_comments",
    "is_task_charter_intent_source",
    "normalize_and_validate_team_allocations",
    "operator_intent_file_path",
    "read_operator_intent_revision",
    "record_operator_intent",
    "record_task_submission_intent",
    "resolve_coordinator_task_submission",
    "resume_pool_workflow",
    "rotate_coordinator_session",
    "scrub_unauthorized_quota_switches",
    "stop_pool_workflow",
    "sync_live_session_record_flags",
]

TaskSubmissionInput = Annotated[
    TaskSubmission | None,
    Field(
        description=(
            "Inline `TaskSubmission` payload (omit or leave null when passing `submission_file`)."
        )
    ),
]
SubmissionFileInput = Annotated[
    str | None,
    Field(
        description=(
            "Path (relative to the session directory or absolute) to a UTF-8 JSON file containing "
            "the `TaskSubmission` object. Recommended for detailed, CJK, or shell-quoted task specs "
            "(especially on `agy`) so large nested payloads are never dropped in transit."
        )
    ),
]


class BaseCoordinatorAgent(BaseAgent):
    """Shared user-facing `Coordinator` entry agent for `TaskPoolWorkflow` subclasses."""

    role_name = "Coordinator"
    activity_kind = "coordinating"
    operator_chat_owned = True
    parse_task_tools = ExpectedToolCalls(step="parse_task", tools=frozenset({"submit_task"}))
    ROTATION_QUIET_SETTLE_SECONDS: ClassVar[float] = 1.2

    def participates_in_node_active_work(self) -> bool:
        """Operator intake and chat turns on `Coordinator` never bind or block exploration nodes."""
        return False

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskPoolWorkflow,
        coordinator_tools: Sequence[Callable[..., Awaitable[Any]]],
    ) -> None:
        """Bind `coordinator_tools` + `rotate_coordinator_session` and render Coordinator prompts."""
        self.workflow: Any = workflow
        self.task = workflow.task
        self.operator_rotation_requested = False
        self.operator_rotation_requested_at = 0.0
        self.operator_rotation_in_flight = False
        self.active_coordinator_event_ids: tuple[str, ...] = ()
        self.active_closeout_candidate_id: str | None = None
        self.active_closeout_intent_revision: int | None = None
        tools = [register_agent_tool(tool, workflow=workflow) for tool in coordinator_tools]
        for builtin_tool in (self.resume_workflow, self.stop_workflow):
            if not any(existing.__name__ == builtin_tool.__name__ for existing in tools):
                tools.append(register_agent_tool(builtin_tool, workflow=workflow))
        if not any(tool.__name__ == rotate_coordinator_session.__name__ for tool in tools):
            tools.append(register_agent_tool(rotate_coordinator_session, coordinator=self))
        if workflow.is_resident_coordinator_enabled():
            tools.extend(
                [
                    register_agent_tool(self.complete_escalation_arbitration),
                    register_agent_tool(self.complete_checkpoint_review),
                    register_agent_tool(self.complete_closeout_verification),
                ]
            )
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.update_system_prompt(
            merge_prompts(
                [
                    workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                    workflow.render_role_prompt(
                        "coordinator/system.j2",
                        {"role_name": self.role_name},
                    ),
                ]
            )
        )

    def deliver_inbox_message(
        self,
        message: str,
        *,
        sender: BaseAgent | str | None = "workflow",
        coalesce_key: str | None = None,
    ) -> None:
        """Record a non-blocking workflow or outer-layer notice in `Coordinator`'s inbox."""
        cleaned = message.strip()
        if not cleaned:
            return
        self.add_to_inbox(cleaned, sender=sender, coalesce_key=coalesce_key)

    async def resume_workflow(self, *, workflow: TaskPoolWorkflow) -> dict[str, object]:
        """Resume execution of a paused, stopped, or standby workflow session."""
        rev = await resume_pool_workflow(workflow)
        await workflow.activate_from_coordinator()
        workflow.on_coordinator_resumed()
        return {
            "resumed": True,
            "revision_number": rev.revision_number,
            "resumed_revision_number": rev.revision_number,
        }

    async def stop_workflow(
        self,
        reason: str,
        *,
        finish_task: bool = False,
        workflow: TaskPoolWorkflow,
    ) -> dict[str, object]:
        """Pause resumably (`finish_task=False`) or conclude (`finish_task=True`) the active session."""
        cleaned = reason.strip()
        if not cleaned:
            raise ToolError("`reason` must be non-empty.")
        return stop_pool_workflow(workflow, cleaned, finish_task=finish_task)

    def _prepare_coordinator_settlement(
        self,
        tool_name: str,
        summary: str,
        followup_directions: Sequence[str] | None,
    ) -> tuple[str, list[str]]:
        self.require_tool_submission(tool_name)
        cleaned_summary = summary.strip()
        if not cleaned_summary:
            raise ToolError("`summary` must be non-empty.")
        cleaned_dirs = [
            item.strip() for item in (followup_directions or ()) if item and item.strip()
        ]
        return cleaned_summary, cleaned_dirs

    def _append_coordinator_decision_log(self, entry: str) -> None:
        log = self.workflow.coordinator_decision_log
        log.append(entry)
        if len(log) > _MAX_COORDINATOR_DECISION_LOG_ENTRIES:
            del log[:-_MAX_COORDINATOR_DECISION_LOG_ENTRIES]

    def _finalize_coordinator_settlement(
        self,
        step: CoordinatorStep,
        log_label: str,
        cleaned_summary: str,
    ) -> None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
        self._append_coordinator_decision_log(f"[{stamp}] {log_label}: {cleaned_summary}")
        if self.active_coordinator_event_ids:
            self.workflow.record_settled_coordinator_events(self.active_coordinator_event_ids)
        write_coordinator_register(
            self.workflow,
            active_state=step,
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
        self.workflow.save_checkpoint()

    async def complete_escalation_arbitration(
        self,
        summary: str,
        *,
        clarified_intent_update: str | None = None,
        followup_directions: list[str] | None = None,
    ) -> dict[str, object]:
        """Settle `ARBITRATE_ESCALATION` with a primary-evidence decision and optional team follow-up."""
        cleaned_summary, cleaned_directions = self._prepare_coordinator_settlement(
            "complete_escalation_arbitration", summary, followup_directions
        )
        if clarified_intent_update and clarified_intent_update.strip():
            clarified = clarified_intent_update.strip()
            record_operator_intent(
                self.workflow.session_directory,
                source="Task requirement clarification",
                note=clarified,
            )
            await self.workflow.relay_operator_intent_update(
                clarified,
                sender=self.get_full_name(),
            )
        if cleaned_directions:
            self.workflow.enqueue_coordinator_followup_directions(
                cleaned_directions,
                source_summary=cleaned_summary,
            )
        self._finalize_coordinator_settlement(
            CoordinatorStep.ARBITRATE_ESCALATION, "ARBITRATE_ESCALATION", cleaned_summary
        )
        return {"arbitrated": True, "summary": cleaned_summary}

    async def complete_checkpoint_review(
        self,
        summary: str,
        *,
        aligned_with_user_intent: bool = True,
        followup_directions: list[str] | None = None,
        open_watchpoints: list[str] | None = None,
    ) -> dict[str, object]:
        """Settle `REVIEW_CHECKPOINT` after auditing stage alignment against original user intent and budget."""
        cleaned_summary, cleaned_directions = self._prepare_coordinator_settlement(
            "complete_checkpoint_review", summary, followup_directions
        )
        if open_watchpoints is not None:
            self.workflow.coordinator_open_watchpoints = [
                wp.strip() for wp in open_watchpoints if wp and wp.strip()
            ]
        if not aligned_with_user_intent or cleaned_directions:
            if cleaned_directions:
                self.workflow.enqueue_coordinator_followup_directions(
                    cleaned_directions,
                    source_summary=cleaned_summary,
                )
            await self.workflow.relay_operator_intent_update(
                cleaned_summary,
                sender=self.get_full_name(),
            )
        status_tag = "aligned" if aligned_with_user_intent else "course-corrected"
        self._finalize_coordinator_settlement(
            CoordinatorStep.REVIEW_CHECKPOINT,
            f"REVIEW_CHECKPOINT ({status_tag})",
            cleaned_summary,
        )
        return {"reviewed": True, "aligned_with_user_intent": bool(aligned_with_user_intent)}

    async def complete_closeout_verification(
        self,
        approved: bool,
        summary: str,
        *,
        inspected_primary_paths: list[str] | None = None,
        followup_directions: list[str] | None = None,
    ) -> dict[str, object]:
        """Settle `VERIFY_CLOSEOUT` by approving final closeout hooks + `TaskStop` or returning gaps to workers."""
        cleaned_summary, cleaned_directions = self._prepare_coordinator_settlement(
            "complete_closeout_verification", summary, followup_directions
        )
        if not self.workflow.has_pending_closeout_request():
            if self.active_coordinator_event_ids:
                self.workflow.record_settled_coordinator_events(self.active_coordinator_event_ids)
                self.workflow.save_checkpoint()
            return {
                "approved": False,
                "stale": True,
                "summary": cleaned_summary,
                "reason": "No pending closeout request remains active (already settled or cleared).",
            }
        if approved:
            pending_intents = await drain_coordinator_notices(self.workflow, self)
            current_intent_rev = await asyncio.to_thread(
                read_operator_intent_revision,
                self.workflow.session_directory,
            )
            intent_rev_advanced = (
                self.active_closeout_intent_revision is not None
                and current_intent_rev > self.active_closeout_intent_revision
            )
            if pending_intents or intent_rev_advanced:
                self.active_closeout_intent_revision = current_intent_rev
                intent_path = operator_intent_file_path(self.workflow.session_directory)
                notice_clause = (
                    f" New notice(s): {'; '.join(ev.summary for ev in pending_intents)}."
                    if pending_intents
                    else ""
                )
                raise ToolError(
                    "New operator steering arrived while auditing closeout."
                    f"{notice_clause} Read `{intent_path}` first before approving closeout, "
                    "and call `complete_closeout_verification(approved=False, ...)` with follow-up "
                    "directions if the new requirement is not yet satisfied."
                )
        cleaned_paths = [p.strip() for p in (inspected_primary_paths or ()) if p and p.strip()]
        if approved and not cleaned_paths:
            raise ToolError(
                "`complete_closeout_verification(approved=True)` requires at least one non-empty "
                "`inspected_primary_paths` entry naming the primary deliverables or artifacts "
                "verified on disk."
            )
        for raw_path in cleaned_paths:
            resolved = safe_expanduser(raw_path)
            if not resolved.is_absolute():
                resolved = (self.workflow.session_directory / resolved).resolve()
            if not resolved.exists():
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )
        if not approved and not cleaned_directions:
            cleaned_directions = [cleaned_summary]
        verdict_tag = "approved" if approved else "rejected_for_followup"
        verified_cid = self.active_closeout_candidate_id
        current_pending_cid = self.workflow.pending_closeout_candidate_id()
        concurrent_newer_closeout = (
            not approved
            and verified_cid is not None
            and current_pending_cid is not None
            and current_pending_cid != verified_cid
        )
        saved_pending_fields: dict[str, object] = {}
        ckpt = getattr(self.workflow, "checkpoint", None)
        if concurrent_newer_closeout and ckpt is not None:
            for field_name in (
                "pending_closeout_due",
                "pending_closeout_candidate_id",
                "pending_closeout_stop_condition",
                "pending_closeout_evidence",
                "pending_stop_condition",
                "pending_stop_evidence",
            ):
                if hasattr(ckpt, field_name):
                    saved_pending_fields[field_name] = getattr(ckpt, field_name)
        cid_clause = f" #{verified_cid}" if verified_cid else ""
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
        self._append_coordinator_decision_log(
            f"[{stamp}] VERIFY_CLOSEOUT ({verdict_tag}{cid_clause}): {cleaned_summary}"
        )
        result = await self.workflow.apply_coordinator_closeout_verdict(
            approved=bool(approved),
            summary=cleaned_summary,
            followup_directions=cleaned_directions,
        )
        restored_pending = False
        if saved_pending_fields and ckpt is not None:
            for field_name, field_value in saved_pending_fields.items():
                if getattr(ckpt, field_name, None) != field_value:
                    setattr(ckpt, field_name, field_value)
                    restored_pending = True
        recorded_missing = bool(
            self.active_coordinator_event_ids
            and not self.workflow.settled_coordinator_event_ids().issuperset(
                self.active_coordinator_event_ids
            )
        )
        if recorded_missing:
            self.workflow.record_settled_coordinator_events(self.active_coordinator_event_ids)
        if verified_cid and isinstance(result, dict):
            result = {**result, "candidate_id": verified_cid}
        write_coordinator_register(
            self.workflow,
            active_state=CoordinatorStep.VERIFY_CLOSEOUT,
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
        if restored_pending or recorded_missing:
            self.workflow.save_checkpoint()
        return result

    def request_operator_confirmed_rotation(self, *, from_ui: bool = False) -> dict[str, object]:
        """Arm an operator-confirmed lossless Coordinator refresh for execution on turn settle."""
        self.operator_rotation_requested = True
        self.operator_rotation_requested_at = time.monotonic()
        if not from_ui:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                loop.create_task(self.await_and_execute_operator_rotation())
        return {
            "scheduled": True,
            "instruction": (
                "Reply in one short plain sentence confirming that the Coordinator conversation is "
                "refreshing now with full verbatim user history and live ledgers, and make no "
                "further tool calls."
            ),
        }

    async def await_and_execute_operator_rotation(self) -> None:
        """Poll briefly after `rotate_coordinator_session` so the 1-line acknowledgment settles first."""
        deadline = time.monotonic() + 30.0
        while not self.workflow.shutting_down and time.monotonic() < deadline:
            await asyncio.sleep(0.3)
            if not self.operator_rotation_requested:
                return
            if await self.poll_operator_confirmed_rotation():
                return

    def is_operator_rotation_busy(self) -> bool:
        """Return whether an active turn or recent transcript write is still settling on Coordinator."""
        if (
            self.operator_rotation_in_flight
            or self.foreground_turn_lock.locked()
            or self.agent_runtime.is_operator_turn_busy()
        ):
            return True
        now = time.monotonic()
        if (now - self.operator_rotation_requested_at) < self.ROTATION_QUIET_SETTLE_SECONDS:
            return True
        if (
            self.agent_runtime.last_stream_activity_at > 0.0
            and (now - self.agent_runtime.last_stream_activity_at)
            < self.ROTATION_QUIET_SETTLE_SECONDS
        ):
            return True
        wall_now = time.time()
        for path in self.agent_runtime.conversation_files():
            with suppress(OSError):
                age = wall_now - path.stat().st_mtime
                if 0.0 <= age < self.ROTATION_QUIET_SETTLE_SECONDS:
                    return True
        return False

    async def poll_operator_confirmed_rotation(self) -> bool:
        """Execute a pending operator-confirmed Coordinator refresh once the active turn is idle."""
        if (
            not self.operator_rotation_requested
            or self.workflow.shutting_down
            or self.is_operator_rotation_busy()
        ):
            return False
        return await self.execute_operator_confirmed_rotation()

    def build_coordinator_handoff_briefing(self) -> Turn1Briefing:
        """Assemble Payload Class 1 on-disk state anchors alongside deterministic user dialogue heritage."""
        verified: list[VerifiedFact] = []
        intent_file = operator_intent_file_path(self.workflow.session_directory)
        if intent_file.is_file():
            verified.append(
                VerifiedFact(
                    source=str(intent_file),
                    fact="Live task requirements and active user notes.",
                )
            )
        coord_reg = write_coordinator_register(
            self.workflow,
            active_state=CoordinatorStep.RESIDENT_WATCH,
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
        if coord_reg.is_file():
            verified.append(
                VerifiedFact(
                    source=str(coord_reg),
                    fact="Persistent Coordinator working register across shifts (charter, budget, exploration map pointer, open watchpoints).",
                )
            )
        return Turn1Briefing(
            kind="boundary",
            clarified_stage_goal=(
                "Seamless operator-confirmed Coordinator session continuation. Anchor first on "
                "`operator_intent.md` and `coordinator_register.md`, then selectively inspect "
                "the filtered `text=` transcript view(s), complete `full=` raw transcript ranges, "
                "and `_index.md` shift directory index listed below so completed earlier requests "
                "are distinguished from active open threads."
            ),
            applicable_principles=(
                "Preserve natural partnership continuity and exact user preferences without "
                "repeating already-answered setup questions.",
                "Decode true user value into `operator_intent.md` and answer status "
                "questions directly from live session state without interrupting healthy workers.",
            ),
            verified_code_and_env_facts=tuple(verified),
            invariants_and_acceptance=(
                TURN1_DISK_VERIFICATION_CONTRACT,
                "Greet the user in one concise natural sentence confirming the refreshed "
                "Coordinator window is ready and aligned with the latest active thread.",
            ),
        )

    def build_store_recovery_handoff_briefing(self) -> Turn1Briefing:
        """Include both `operator_intent.md` and `coordinator_register.md` on store recovery."""
        return self.build_coordinator_handoff_briefing()

    async def execute_operator_confirmed_rotation(self) -> bool:
        """Archive the degraded Coordinator transcript, rebind in place, and deliver Class-1 heritage.

        Rotation flow:
            flush turn usage --> reset_conversation(allow_operator_chat_reset=True)
                             --> rebind_live_entry_pane(focus=False) on `forersi_entry`
                             --> write_pending_turn1_briefing(kind="boundary", Class-1 heritage)
                             --> run_unstructured_turn("coordinator_handoff") into fresh window
        """
        if self.operator_rotation_in_flight or self.workflow.shutting_down:
            return False
        self.operator_rotation_in_flight = True
        self.operator_rotation_requested = False
        try:
            with suppress(OSError, ValueError, sqlite3.Error):
                self.workflow.record_member_turn_usage(self)
            briefing = self.build_coordinator_handoff_briefing()
            reset_ok = await self.reset_conversation(allow_operator_chat_reset=True)
            if not reset_ok:
                return False
            write_pending_turn1_briefing(
                self.workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="boundary",
                reason="operator_confirmed_coordinator_rotation",
                role=self.role_name,
                planned=True,
                briefing=briefing,
            )
            await self.run_unstructured_turn(
                "Your Coordinator conversation was refreshed on user confirmation. Anchor first "
                "on `operator_intent.md` and your Coordinator register on disk, then use "
                "`read_file` selectively across the full arc of the filtered `text=` transcript "
                "view(s) listed in your Turn-1 briefing (jumping to `[Lstart-Lend]` ranges in the "
                "complete `full=` transcript or the `_index.md` shift directory index as needed), "
                "and post one short natural sentence letting the user know the refreshed window "
                "is ready.",
                step="coordinator_handoff",
            )
            self.workflow.publish_agent_states()
            return True
        finally:
            self.operator_rotation_in_flight = False

    async def receive_task(self) -> None:
        """Parse `--task` once when configured; subsequent Coordinator turns are operator-driven."""
        task_file = self.workflow_config.task
        reparse = bool(getattr(self.workflow, "subworkflow_reparse_task", False))
        if task_file is None or (self.task.current_task is not None and not reparse):
            return
        if self.workflow.standby:
            await self.workflow.wait_until_active()
        reparse = bool(getattr(self.workflow, "subworkflow_reparse_task", False))
        if self.workflow.shutting_down or (self.task.current_task is not None and not reparse):
            return
        from forersi.sessions.location import PORTABLE_TASK_FILENAME
        from forersi.workflow_runtimes.exploration_pool.starter_tasks import builtin_task_data_dir

        startup_task_file = task_file
        if builtin_task_data_dir(task_file) is not None:
            portable_task = (
                self.workflow.session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / "task"
                / PORTABLE_TASK_FILENAME
            )
            if portable_task.is_file() and (portable_task.parent / "data").is_dir():
                startup_task_file = portable_task.resolve()
        submission_path = (
            self.workflow.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / "task"
            / "submission.json"
        ).resolve()
        effective_entry_model = (
            self.workflow.config.entry_model or self.workflow.default_agent_config.model
        )
        effective_entry_effort = (
            self.workflow.config.entry_effort
            if self.workflow.config.entry_effort is not None
            else (
                self.workflow.default_agent_config.effort
                if self.workflow.config.entry_model is None
                else None
            )
        )
        default_role_skeleton_summary = _format_default_role_skeleton_summary(self.workflow)
        startup_intake_block = await asyncio.to_thread(
            _build_startup_intake_context,
            startup_task_file,
            session_directory=self.workflow.session_directory,
            working_directory=self.workflow.working_directory,
            default_harness=canonical_harness_name(self.workflow.default_agent_config.harness),
            default_model=effective_entry_model,
            default_effort=effective_entry_effort,
            entry_model=self.workflow.config.entry_model,
            cli_cost_budget=self.workflow.cli_cost_budget,
            cli_time_budget=self.workflow.cli_time_budget,
            default_role_skeleton_summary=default_role_skeleton_summary,
        )
        submission_file_hint = (
            "For detailed, CJK, or shell-quoted task specs (especially on `agy`), write the "
            f"`TaskSubmission` JSON object directly to `{submission_path}` via `write_file` "
            "and call `submit_task(submission_file=...)` instead of nesting the entire payload inline."
        )
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                        "include_shared_messages": False,
                    },
                ),
                self.workflow.render_role_prompt(
                    "coordinator/parse_task.j2",
                    {
                        "startup_task_file": str(startup_task_file),
                        "attached_inner_session": self.workflow.config.attach_inner,
                    },
                ),
                startup_intake_block,
                submission_file_hint,
            ]
        )
        submitted = False
        while not self.workflow.shutting_down:
            try:
                submitted = await self.request_submission(
                    prompt,
                    self.parse_task_tools,
                    max_attempts=2,
                    retry_prompt=(
                        f"Your task analysis for `{startup_task_file}` is already in context: "
                        f"write the `TaskSubmission` JSON to `{submission_path}` if not yet "
                        "written and call `submit_task(submission_file=...)` directly now without "
                        "repeating prior reads or prose."
                    ),
                )
                break
            except BaseException as error:
                if await self.try_recover_coordinator_quota(error):
                    continue
                if first_recoverable_fault(error) is not None:
                    if not await asyncio.to_thread(self.has_substantive_work_history):
                        try:
                            await self.agent_runtime.discard_unsettled_conversation(
                                rebind_entry_pane=False
                            )
                        except TURN_RUNTIME_EXCEPTIONS as exc:
                            logger.debug(
                                "Failed to discard unsettled Coordinator conversation on recoverable fault for {}: {}",
                                self.get_full_name(),
                                exc,
                            )
                    self.workflow.shutting_down = True
                raise
        if not submitted:
            if self.workflow.shutting_down:
                return
            attempts = min(self.workflow_config.max_attempts, 2)
            raise AgentStepSubmissionError(
                f"{self.agent_name} did not submit {startup_task_file} after {attempts} attempts.",
                agent=self,
                step=self.parse_task_tools.step,
            )
        self.workflow.subworkflow_reparse_task = False

    async def try_recover_coordinator_quota(self, error: BaseException) -> bool:
        """Report Coordinator quota exhaustion and reconnect onto a rotated backup account when available."""
        quota_errors = extract_quota_errors(error)
        if not quota_errors or self.workflow.shutting_down:
            return False
        scheduler = self.workflow.agent_scheduler
        agent_config = self.agent_runtime.agent_config
        harness = canonical_harness_name(agent_config.harness)
        if not quota_errors[0].quota_reported:
            await scheduler.report_quota_exhausted(self, reason=str(quota_errors[0]))
            quota_errors[0].quota_reported = True
        if scheduler.is_pair_exhausted(harness, agent_config.model):
            return False
        if self.state in (
            AgentState.FAILED,
            AgentState.PAUSED,
            AgentState.QUOTA_EXHAUSTED,
        ):
            await self.set_state(self.idle_state)
        reconnected = await self.refresh_tools_if_needed()
        if (
            not self.agent_runtime.dormant
            and not self.agent_runtime.closed
            and not self.agent_runtime.headless_active
        ):
            return reconnected and not self.agent_runtime.profile_reload_pending
        return not self.agent_runtime.profile_reload_pending


_MAX_INLINE_STARTUP_TASK_BYTES = 24_576


def build_default_healthy_role_skeleton(
    workflow: TaskPoolWorkflow,
    *,
    role_quotas: Sequence[tuple[str, int]],
    cross_family_roles: Collection[str] = ("Checker", "Watchdog"),
) -> dict[str, list[AgentAllocation]]:
    """Build a 0-token healthy, Opus-free, cross-family-when-available role allocation skeleton."""
    from forersi.agent_runtimes.account_profiles import (
        healthy_family_canonical_slugs,
        summarize_session_model_family_readiness,
    )
    from forersi.workflow_runtimes.handoffs.roster import is_opus_model

    default_harness = canonical_harness_name(
        workflow.config.harness or workflow.default_agent_config.harness
    )
    entry_model = (workflow.config.entry_model or "").strip() or None
    entry_effort = workflow.config.entry_effort
    allow_opus = is_opus_model(entry_model)

    rows = summarize_session_model_family_readiness(
        workflow.session_directory,
        default_harness=default_harness,
        entry_model=entry_model,
    )
    healthy_candidates: list[tuple[CanonicalHarness, str]] = []
    for short_harness, family, healthy_n, _, _, _ in rows:
        if healthy_n <= 0:
            continue
        cand_harness = canonical_harness_name(short_harness)
        for slug in healthy_family_canonical_slugs(
            short_harness,
            family,
            default_harness=default_harness,
            entry_model=entry_model,
        ):
            if not allow_opus and is_opus_model(slug):
                continue
            pair = (cand_harness, slug)
            if pair not in healthy_candidates:
                healthy_candidates.append(pair)

    if entry_model is not None:
        primary_harness: CanonicalHarness = default_harness
        primary_model: str | None = entry_model
    elif (
        same_harness_match := next((p for p in healthy_candidates if p[0] == default_harness), None)
    ) is not None:
        primary_harness, primary_model = same_harness_match
    elif healthy_candidates:
        primary_harness, primary_model = healthy_candidates[0]
    else:
        primary_harness = default_harness
        primary_model = default_harness_allocation_model(
            default_harness,
            session_directory=workflow.session_directory,
        )

    primary_family = infer_model_family(primary_harness, primary_model)
    cross_harness, cross_model = next(
        (
            p
            for p in healthy_candidates
            if p[0] == primary_harness and infer_model_family(*p) != primary_family
        ),
        None,
    ) or next(
        (p for p in healthy_candidates if infer_model_family(*p) != primary_family),
        (primary_harness, primary_model),
    )
    cross_role_set = set(cross_family_roles)
    high_reasoning_roles = frozenset(
        str(role) for role in getattr(type(workflow), "default_high_reasoning_roles", ())
    )
    allowed_entry_models = (entry_model,) if entry_model else ()

    def _resolve_skeleton_effort(
        role_name: str,
        target_harness: CanonicalHarness,
        target_model: str | None,
    ) -> ReasoningEffort | None:
        if (
            entry_effort is not None
            and target_harness == default_harness
            and target_model == entry_model
        ):
            return entry_effort
        if role_name not in high_reasoning_roles:
            return None
        try:
            _, resolved_effort = normalize_and_validate_harness_model_effort(
                target_harness,
                target_model,
                None,
                default_effort="high",
                allowed_models=allowed_entry_models,
                session_directory=workflow.session_directory,
            )
        except ValueError:
            return None
        return resolved_effort

    return {
        role_name: [
            AgentAllocation(
                harness=(th := cross_harness if role_name in cross_role_set else primary_harness),
                model=(tm := cross_model if role_name in cross_role_set else primary_model),
                effort=_resolve_skeleton_effort(role_name, th, tm),
                quota=quota,
            )
        ]
        for role_name, quota in role_quotas
        if quota > 0
    }


def _format_default_role_skeleton_summary(workflow: TaskPoolWorkflow) -> str | None:
    """Format a compact 1-line summary of the 0-token default role skeleton for Coordinator intake."""
    available_roles = {*workflow.agent_roles, *workflow.companion_role_names}
    if workflow.workflow_name == "rsi-default":
        quotas: list[tuple[str, int]] = [("Supervisor", 1), ("Checker", 1)]
        if "Watchdog" in available_roles:
            quotas.append(("Watchdog", 1))
        role_quotas: tuple[tuple[str, int], ...] = tuple(quotas)
    elif workflow.workflow_name == "forersi-maintain":
        quotas = [("Maintainer", 1), ("Checker", 1)]
        if "Watchdog" in available_roles:
            quotas.append(("Watchdog", 1))
        role_quotas = tuple(quotas)
    elif "Explorer" in available_roles and "Checker" in available_roles:
        quotas = [("Explorer", 1)]
        if "Experimenter" in available_roles:
            quotas.append(("Experimenter", 1))
        quotas.append(("Checker", 1))
        if "Watchdog" in available_roles:
            quotas.append(("Watchdog", 1))
        role_quotas = tuple(quotas)
    else:
        return None
    skeleton = build_default_healthy_role_skeleton(workflow, role_quotas=role_quotas)
    if not skeleton:
        return None
    parts = [
        f"{role}=`{allocs[0].harness}:{allocs[0].model or 'native-default'}"
        f"{f'@{allocs[0].effort}' if allocs[0].effort else ''}` (q={allocs[0].quota})"
        for role, allocs in skeleton.items()
        if allocs
    ]
    return ", ".join(parts)


def _build_startup_intake_context(
    startup_task_file: Path,
    *,
    session_directory: Path | None = None,
    working_directory: Path,
    default_harness: str,
    default_model: str | None,
    default_effort: str | None,
    entry_model: str | None = None,
    cli_cost_budget: float | None = None,
    cli_time_budget: float | None = None,
    default_role_skeleton_summary: str | None = None,
) -> str:
    """Build a zero-LLM startup intake block with host facts, pool health, sibling `data/`, and inline task text.

    Called by `BaseCoordinatorAgent.receive_task` so self-contained `--task` intake settles in
    1-2 tool calls without exploratory `read_file` / `ls` / `nproc` shell probes or guessing
    signed-in OAuth model-family health when `--model` is omitted.
    """
    from forersi.agent_runtimes.account_profiles import (
        format_session_model_family_readiness_line,
    )

    resolved_task = startup_task_file.expanduser().resolve()
    model_desc = (
        f"`{default_model}`"
        if default_model
        else "harness native default (auto-resolved onto a healthy slug when `agent_team.roles` is omitted)"
    )
    effort_desc = (
        f"`{default_effort}` (omit `effort` in `submit_task` to inherit)"
        if default_effort
        else "default (omit `effort` to inherit)"
    )
    lines: list[str] = [
        "Pre-verified startup environment snapshot (no exploratory shell sweep needed):",
        f"- Host CPUs: `{os.cpu_count() or 1}` logical core(s); Python: `{sys.executable}`; "
        f"working directory: `{working_directory.resolve()}`",
        f"- Active default backend: harness=`{default_harness}`, model={model_desc}, "
        f"effort={effort_desc}",
    ]
    cli_parts: list[str] = []
    if cli_cost_budget is not None:
        cli_parts.append(f"cost_budget={format_usd(cli_cost_budget)}")
    if cli_time_budget is not None:
        cli_parts.append(f"time_budget={cli_time_budget:g}s")
    if cli_parts:
        lines.append(
            "- Pre-filled CLI budgets (auto-applied on `submit_task`, no need to re-specify): "
            + ", ".join(cli_parts)
        )
    if default_role_skeleton_summary:
        lines.append(
            "- Pre-filled healthy role skeleton (pass `agent_team.roles={}` to inherit unless custom "
            f"models or slot counts are needed): {default_role_skeleton_summary}"
        )
    if pool_health_line := format_session_model_family_readiness_line(
        session_directory,
        default_harness=default_harness,
        entry_model=entry_model if entry_model is not None else default_model,
    ):
        lines.append(pool_health_line)
    sibling_data = resolved_task.parent / "data"
    if sibling_data.is_dir():
        data_entries: list[str] = []
        with suppress(OSError):
            data_entries = sorted(
                entry.name for entry in sibling_data.iterdir() if not entry.name.startswith(".")
            )
        shown = ", ".join(f"`{name}`" for name in data_entries[:16]) or "empty"
        more = f" (+{len(data_entries) - 16} more)" if len(data_entries) > 16 else ""
        lines.append(
            f"- Bundled sibling `data/` directory: `{sibling_data.resolve()}` ({shown}{more})"
        )
    if resolved_task.is_file():
        with suppress(OSError, UnicodeError):
            raw_bytes = resolved_task.read_bytes()
            if len(raw_bytes) <= _MAX_INLINE_STARTUP_TASK_BYTES:
                task_text = raw_bytes.decode("utf-8", errors="replace").strip()
                if task_text:
                    max_ticks = max(
                        (len(m.group(0)) for m in re.finditer(r"`+", task_text)),
                        default=2,
                    )
                    fence = "`" * max(3, max_ticks + 1)
                    lines.extend(
                        [
                            "",
                            f"Verbatim contents of `{resolved_task}`:",
                            f"{fence}markdown",
                            task_text,
                            fence,
                        ]
                    )
    return "\n".join(lines)


def resolve_coordinator_task_submission(
    task_submission: TaskSubmission | None,
    submission_file: str | None,
    *,
    session_directory: Path,
) -> TaskSubmission:
    """Resolve `TaskSubmission` from inline MCP args or a UTF-8 JSON file on disk."""
    clean_file = submission_file.strip() if submission_file else ""
    if task_submission is not None and clean_file:
        raise ToolError("Pass either `task_submission` or `submission_file`, not both.")
    if task_submission is not None:
        return task_submission
    if not clean_file:
        suggested_path = (
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "submission.json"
        ).resolve()
        raise ToolError(
            "Provide either `task_submission` or `submission_file`. If an inline "
            "`task_submission` arrived as `null`, the harness dropped a large or deeply "
            "quoted payload during tool-call serialization: write the JSON object via "
            f"`write_file` to `{suggested_path}` and call `submit_task(submission_file=...)`."
        )
    candidate = Path(clean_file).expanduser()
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (session_directory / candidate).resolve()
    )
    if not resolved.is_file():
        raise ToolError(f"`submission_file` does not exist or is not a file: {resolved}")
    try:
        raw_text = resolved.read_text(encoding="utf-8")
        return TaskSubmission.model_validate_json(raw_text)
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise ToolError(f"Invalid task submission in `{resolved}`: {error}") from error


_ELASTIC_SLOTS_USER_TOKENS: tuple[str, ...] = (
    "elastic_slots",
    "elastic-slots",
    "elastic slots",
    "弹性槽",
    "弹性并发",
    "弹性扩容",
)
_AUTO_RESUME_USER_TOKENS: tuple[str, ...] = (
    "auto_resume_on_quota_reset",
    "auto-resume-on-quota-reset",
    "auto_resume",
    "auto-resume",
    "自动续跑",
    "额度重置自动恢复",
    "配额重置自动恢复",
)


def extract_operator_raw_texts(workflow: TaskPoolWorkflow) -> str:
    """Collect raw `--task` file text and operator user turns (excluding Coordinator tool args)."""
    chunks: list[str] = []
    candidate_files: list[Path] = []
    candidate_session_dirs: list[Path] = [workflow.session_directory]
    if workflow.config.task is not None:
        candidate_files.append(workflow.config.task.expanduser())
    if (
        outer_dir := read_parent_outer_session_dir(workflow.session_directory)
    ) is not None and outer_dir.resolve() != workflow.session_directory.resolve():
        candidate_session_dirs.append(outer_dir)
    for sess_dir in candidate_session_dirs:
        candidate_files.append(
            sess_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "source_task.md"
        )
    seen_files: set[Path] = set()
    for task_path in candidate_files:
        resolved_task = task_path.expanduser().resolve()
        if resolved_task in seen_files:
            continue
        seen_files.add(resolved_task)
        if resolved_task.is_file():
            with suppress(OSError, UnicodeDecodeError):
                chunks.append(resolved_task.read_text(encoding="utf-8", errors="replace"))
    seen_txs: set[Path] = set()
    for sess_dir in candidate_session_dirs:
        for tx_raw in coordinator_transcript_paths(sess_dir):
            tx_path = Path(tx_raw).expanduser().resolve()
            if tx_path in seen_txs or not tx_path.is_file():
                continue
            seen_txs.add(tx_path)
            with suppress(OSError, UnicodeDecodeError):
                for raw_line in tx_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = raw_line.strip()
                    if not stripped.startswith("{"):
                        continue
                    with suppress(json.JSONDecodeError):
                        rec = json.loads(stripped)
                        if not isinstance(rec, Mapping):
                            continue
                        rtype = str(rec.get("type") or "")
                        if rtype == "USER_INPUT" and isinstance(rec.get("content"), str):
                            chunks.append(rec["content"])
                        elif (
                            isinstance(msg := rec.get("message"), Mapping)
                            and msg.get("role") == "user"
                        ):
                            content = msg.get("content")
                            if isinstance(content, str):
                                chunks.append(content)
                            elif isinstance(content, list):
                                for blk in content:
                                    if isinstance(blk, Mapping) and blk.get("type") == "text":
                                        chunks.append(str(blk.get("text") or ""))
                        elif (
                            rtype == "event_msg"
                            and isinstance(pl := rec.get("payload"), Mapping)
                            and pl.get("type") == "user_message"
                        ):
                            chunks.append(str(pl.get("message") or ""))
    return "\n".join(chunks).lower()


def scrub_unauthorized_quota_switches(
    workflow: TaskPoolWorkflow,
    task_submission: TaskSubmission,
    effective_roles: Mapping[str, list[AgentAllocation]],
    *,
    disk_auto_resume: bool | None,
) -> tuple[TaskSubmission, dict[str, list[AgentAllocation]]]:
    """Keep default-off `elastic_slots` and `auto_resume_on_quota_reset` off unless user-authorized."""
    team = task_submission.agent_team
    has_model_elastic = team.elastic_slots is True or any(
        alloc.elastic_slots is True
        for allocs in (*team.roles.values(), *effective_roles.values())
        for alloc in allocs
    )
    has_model_auto_resume = (
        disk_auto_resume is None
        and not workflow.config.auto_resume_on_quota_reset
        and task_submission.constraints.auto_resume_on_quota_reset is True
    )
    if not (not workflow.config.elastic_slots and has_model_elastic) and not has_model_auto_resume:
        return task_submission, {k: list(v) for k, v in effective_roles.items()}

    operator_text = extract_operator_raw_texts(workflow)
    cleaned_effective = {k: list(v) for k, v in effective_roles.items()}
    updated_sub = task_submission

    if (
        not workflow.config.elastic_slots
        and has_model_elastic
        and not any(tok in operator_text for tok in _ELASTIC_SLOTS_USER_TOKENS)
    ):
        scrubbed_team_roles = {
            rname: [
                alloc.model_copy(update={"elastic_slots": None})
                if alloc.elastic_slots is True
                else alloc
                for alloc in rallocs
            ]
            for rname, rallocs in team.roles.items()
        }
        cleaned_effective = {
            rname: [
                alloc.model_copy(update={"elastic_slots": None})
                if alloc.elastic_slots is True
                else alloc
                for alloc in rallocs
            ]
            for rname, rallocs in cleaned_effective.items()
        }
        updated_sub = updated_sub.model_copy(
            update={
                "agent_team": team.model_copy(
                    update={
                        "elastic_slots": None if team.elastic_slots is True else team.elastic_slots,
                        "roles": scrubbed_team_roles,
                    }
                )
            }
        )

    if has_model_auto_resume and not any(tok in operator_text for tok in _AUTO_RESUME_USER_TOKENS):
        updated_sub = updated_sub.model_copy(
            update={
                "constraints": updated_sub.constraints.model_copy(
                    update={"auto_resume_on_quota_reset": None}
                )
            }
        )
    return updated_sub, cleaned_effective


def normalize_and_validate_team_allocations(
    workflow: TaskPoolWorkflow,
    roles: Mapping[str, Sequence[AgentAllocation]],
    *,
    error_prefix: str = "Task declaration was not accepted",
) -> dict[str, list[AgentAllocation]]:
    """Canonicalize and validate every `(harness, model, effort)` tuple in `roles` before admission.

    Called by `commit_coordinator_task_submission` and Layer-2 inner submission validation so
    display names normalize into executable canonical slugs, standalone models never inherit
    unsupported `--effort`, and unrecognized models or invalid effort tiers fail cleanly in-turn
    with `ToolError` regardless of whether `cost_budget` is set.
    """
    allowed_entry_models = (workflow.config.entry_model,) if workflow.config.entry_model else ()
    normalized_roles: dict[str, list[AgentAllocation]] = {}
    for role_name, allocations in roles.items():
        cleaned_allocs: list[AgentAllocation] = []
        for alloc in allocations:
            norm_h = canonical_harness_name(alloc.harness or workflow.config.harness_or_default)
            try:
                norm_model, norm_effort = normalize_and_validate_harness_model_effort(
                    norm_h,
                    alloc.model,
                    alloc.effort,
                    default_effort=workflow.config.entry_effort,
                    allowed_models=allowed_entry_models,
                    session_directory=workflow.session_directory,
                )
            except ValueError as error:
                raise ToolError(f"{error_prefix}: role {role_name!r}: {error}") from error
            if norm_model != alloc.model or norm_effort != alloc.effort:
                cleaned_allocs.append(
                    alloc.model_copy(update={"model": norm_model, "effort": norm_effort})
                )
            else:
                cleaned_allocs.append(alloc)
        normalized_roles[role_name] = cleaned_allocs
    return normalized_roles


async def commit_coordinator_task_submission(
    workflow: TaskPoolWorkflow,
    task_submission: TaskSubmission,
    effective_roles: Mapping[str, list[AgentAllocation]],
    *,
    before_backend_check: Callable[[], None] | None = None,
) -> tuple[TaskRevision | None, TaskRevision]:
    """Validate model/effort pairs, pricing, custom pre-checks, and backend auth, then commit quotas."""
    # Break import cycle with quota_recovery -> workflow_runtimes.
    from forersi.workflow_runtimes.handoffs.quota_recovery import quota_auto_resume_preference

    explicit_cadence_fields = set(
        task_submission.constraints.model_fields_set & set(CADENCE_CONSTRAINT_FIELDS)
    )
    if (prior_task := workflow.task.current_task) is not None:
        prior_constraints = prior_task.task_submission.constraints
        carried_cadence = {
            field_name: getattr(prior_constraints, field_name)
            for field_name in CADENCE_CONSTRAINT_FIELDS
            if field_name not in explicit_cadence_fields
        }
        if carried_cadence:
            task_submission = task_submission.model_copy(
                update={
                    "constraints": task_submission.constraints.model_copy(update=carried_cadence)
                }
            )
        # Preserve already-configured sidecar roles omitted from revision >= 2 edits
        # (explicit `quota=0` or `[]` entries remain authoritative and disable the sidecar).
        preserved_sidecars = {
            role_name: [alloc.model_copy() for alloc in prior_allocs]
            for role_name, prior_allocs in prior_task.task_submission.agent_team.roles.items()
            if role_name in workflow.companion_role_names
            and role_name not in task_submission.agent_team.roles
            and prior_allocs
        }
        if preserved_sidecars:
            task_submission = task_submission.model_copy(
                update={
                    "agent_team": task_submission.agent_team.model_copy(
                        update={
                            "roles": {
                                **task_submission.agent_team.roles,
                                **preserved_sidecars,
                            }
                        }
                    )
                }
            )
            effective_roles = {**effective_roles, **preserved_sidecars}

    disk_auto_resume = (
        await asyncio.to_thread(quota_auto_resume_preference, workflow.session_directory)
        if workflow.task.current_task is None
        else (True if workflow.config.auto_resume_on_quota_reset else None)
    )
    task_submission, effective_roles = await asyncio.to_thread(
        scrub_unauthorized_quota_switches,
        workflow,
        task_submission,
        effective_roles,
        disk_auto_resume=disk_auto_resume,
    )

    normalized_declared_roles = normalize_and_validate_team_allocations(
        workflow,
        task_submission.agent_team.roles,
    )
    effective_roles = normalize_and_validate_team_allocations(
        workflow,
        effective_roles,
    )
    task_submission = task_submission.model_copy(
        update={
            "agent_team": task_submission.agent_team.model_copy(
                update={"roles": normalized_declared_roles}
            )
        }
    )

    if workflow.task.current_task is None:
        if disk_auto_resume is not None:
            workflow.config.auto_resume_on_quota_reset = disk_auto_resume
            if task_submission.constraints.auto_resume_on_quota_reset is None:
                task_submission = task_submission.model_copy(
                    update={
                        "constraints": task_submission.constraints.model_copy(
                            update={"auto_resume_on_quota_reset": disk_auto_resume}
                        )
                    }
                )
        elif (
            workflow.config.auto_resume_on_quota_reset
            and task_submission.constraints.auto_resume_on_quota_reset is None
        ):
            task_submission = task_submission.model_copy(
                update={
                    "constraints": task_submission.constraints.model_copy(
                        update={"auto_resume_on_quota_reset": True}
                    )
                }
            )
    was_reparse = bool(getattr(workflow, "subworkflow_reparse_task", False))
    usage_summary = await asyncio.to_thread(workflow.collect_usage)
    effective_budget = await asyncio.to_thread(
        resolve_effective_session_budget_and_usage,
        workflow.session_directory,
        own_usage=usage_summary,
        active_seconds=workflow.task.elapsed_seconds,
    )
    synced_usage = (
        effective_budget.combined_usage
        if effective_budget.is_coupled and effective_budget.is_outer_session
        else usage_summary
    )
    workflow.task.sync_usage(
        total_tokens=synced_usage.total.total_tokens,
        cost_usd=synced_usage.total.cost_usd,
        by_harness=synced_usage.by_harness,
        priced_tokens=synced_usage.total.priced_tokens,
        unpriced_tokens=synced_usage.total.unpriced_tokens,
    )
    parent_outer_dir = await asyncio.to_thread(
        read_parent_outer_session_dir, workflow.session_directory
    )
    applied_cli_budgets = False
    if parent_outer_dir is None and (workflow.task.current_task is None or was_reparse):
        cli_constraint_updates = {
            **(
                {"cost_budget": workflow.cli_cost_budget}
                if workflow.cli_cost_budget is not None
                else {}
            ),
            **(
                {"time_budget": workflow.cli_time_budget}
                if workflow.cli_time_budget is not None
                else {}
            ),
        }
        if cli_constraint_updates:
            applied_cli_budgets = True
            task_submission = task_submission.model_copy(
                update={
                    "constraints": task_submission.constraints.model_copy(
                        update=cli_constraint_updates
                    )
                }
            )
    parent_cost_budget = (
        (await asyncio.to_thread(read_task_budgets, parent_outer_dir)).cost_budget
        if parent_outer_dir is not None
        else None
    )
    requires_priced_models = (
        task_submission.constraints.cost_budget is not None or parent_cost_budget is not None
    )
    if requires_priced_models and (
        unpriced := find_unpriced_budget_models(workflow, effective_roles, synced_usage)
    ):
        models_text = ", ".join(repr(name) for name in unpriced)
        raise ToolError(
            "Task declaration was not accepted: constraints.cost_budget requires USD pricing "
            f"for every active model, but no rate was found for {models_text}. Configure "
            f"per-1M-token USD rates in {user_pricing_path()} or use constraints.token_budget instead."
        )
    if parent_outer_dir is not None:
        inherited_cadence: dict[str, object] = {}
        outer_rev_num, outer_rev_payload = await asyncio.to_thread(
            read_latest_task_revision_with_number, parent_outer_dir
        )
        if outer_rev_num > 0:
            outer_cadence = await asyncio.to_thread(
                resolve_exploration_cadence_policy,
                parent_outer_dir,
                revision_payload=outer_rev_payload,
                revision_number=outer_rev_num,
            )
            inherited_cadence["watchdog_reflection_interval"] = (
                outer_cadence.watchdog_reflection_interval
            )
            for field_name in CADENCE_CONSTRAINT_FIELDS:
                if field_name == "watchdog_reflection_interval":
                    continue
                outer_val = getattr(outer_cadence, field_name)
                if (
                    outer_val != CADENCE_DEFAULT_VALUES[field_name]
                    or outer_rev_num > 1
                    or outer_cadence.has_overrides
                    or field_name not in explicit_cadence_fields
                ):
                    inherited_cadence[field_name] = outer_val
            explicit_cadence_fields.update(inherited_cadence.keys())
        task_submission = task_submission.model_copy(
            update={
                "constraints": task_submission.constraints.model_copy(
                    update={
                        **inherited_cadence,
                        "cost_budget": None,
                        "token_budget": None,
                        "time_budget": None,
                        "harness_budgets": {},
                    }
                )
            }
        )

    if before_backend_check is not None:
        before_backend_check()

    if problem := await check_team_backends_ready(workflow, effective_roles):
        raise ToolError(f"Task declaration was not accepted: {problem}")

    requested_skill_specs = list(
        dict.fromkeys(
            cleaned
            for allocs in effective_roles.values()
            for alloc in allocs
            for raw_skill in alloc.skills
            if raw_skill and (cleaned := raw_skill.strip())
        )
    )
    missing_skills = [
        spec
        for spec in requested_skill_specs
        if spec not in workflow.agent_scheduler.available_session_skill_names
    ]
    if missing_skills:
        try:
            await asyncio.to_thread(
                workflow.refresh_session_skills,
                missing_skills,
                working_directory=workflow.working_directory,
            )
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error

    from forersi.workflow_runtimes.knowledge.resolver import parse_knowledge_slice_spec

    explicit_extra_kbs = [
        cleaned
        for raw_kb in task_submission.extra_knowledge
        if raw_kb and (cleaned := raw_kb.strip())
    ]
    alloc_kb_specs = [
        cleaned
        for allocs in effective_roles.values()
        for alloc in allocs
        for raw_kb in alloc.knowledge
        if raw_kb and (cleaned := raw_kb.strip())
    ]
    available_kbs_lower = {
        item.lower() for item in workflow.agent_scheduler.available_session_knowledge_names
    }
    missing_alloc_kbs: list[str] = []
    for spec in alloc_kb_specs:
        try:
            pkg_tok, _ = parse_knowledge_slice_spec(spec)
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error
        if (
            pkg_tok not in workflow.agent_scheduler.available_session_knowledge_names
            and pkg_tok.lower() not in available_kbs_lower
        ):
            missing_alloc_kbs.append(spec)
    kbs_to_snapshot = list(dict.fromkeys([*explicit_extra_kbs, *missing_alloc_kbs]))
    if kbs_to_snapshot:
        try:
            await asyncio.to_thread(
                workflow.refresh_session_knowledge,
                kbs_to_snapshot,
                working_directory=workflow.working_directory,
            )
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error

    try:
        team = task_submission.agent_team
        effective_with_overrides = workflow.apply_surviving_watchdog_quota_overrides(
            effective_roles,
            declared_roles=team.roles,
        )
        scheduler_roles = await workflow.with_standby_harness_allocations(
            effective_with_overrides,
            constraints=task_submission.constraints,
        )
        async with workflow.agent_scheduler.role_quota_update(
            scheduler_roles,
            auto_compact_tokens=team.effective_auto_compact_tokens,
            elastic_slots=team.elastic_slots,
        ):
            previous = workflow.task.current_task
            force_new_revision = False
            if previous is not None and explicit_cadence_fields:
                wf_ckpt = getattr(workflow, "checkpoint", None)
                if wf_ckpt is not None and any(
                    getattr(wf_ckpt, f"{f}_override", None) is not None
                    for f in explicit_cadence_fields
                ):
                    force_new_revision = True
                eff_pol_fn: Callable[[], ExplorationCadencePolicy] | None = getattr(
                    workflow, "effective_exploration_policy", None
                )
                if not force_new_revision and callable(eff_pol_fn):
                    eff_pol = await asyncio.to_thread(eff_pol_fn)
                    if eff_pol.has_overrides or any(
                        getattr(eff_pol, f) != getattr(task_submission.constraints, f)
                        for f in explicit_cadence_fields
                    ):
                        force_new_revision = True
                list_inners: Callable[[], Sequence[Path]] | None = getattr(
                    workflow, "list_existing_managed_inner_directories", None
                )
                if not force_new_revision and callable(list_inners):
                    inner_dirs = list(await asyncio.to_thread(list_inners))
                    if inner_dirs:

                        def _has_divergent_inner_cadence() -> bool:
                            for inner_dir in inner_dirs:
                                inner_pol = resolve_exploration_cadence_policy(inner_dir)
                                if inner_pol.has_overrides or any(
                                    getattr(inner_pol, f) != getattr(task_submission.constraints, f)
                                    for f in explicit_cadence_fields
                                ):
                                    return True
                            return False

                        force_new_revision = await asyncio.to_thread(_has_divergent_inner_cadence)
            # `Task.publish_task` calls `notify_observers()` which mutates `asyncio.Event` `self.changed`
            # and therefore must execute on the event-loop thread.
            revision = workflow.task.publish_task(
                task_submission,
                allow_clear_stop=workflow.can_clear_task_stop,
                explicit_cadence_fields=frozenset(explicit_cadence_fields),
                force_new_revision=force_new_revision,
            )
            workflow.reconcile_watchdog_quota_overrides(revision)
            if applied_cli_budgets:
                workflow.cli_cost_budget = None
                workflow.cli_time_budget = None
            workflow.subworkflow_reparse_task = False
            workflow.can_clear_task_stop = False
            has_submission_auto_resume = (
                task_submission.constraints.auto_resume_on_quota_reset is not None
            )
            if has_submission_auto_resume:
                workflow.config.auto_resume_on_quota_reset = bool(
                    task_submission.constraints.auto_resume_on_quota_reset
                )
            if team.elastic_slots is not None:
                workflow.config.elastic_slots = bool(team.elastic_slots)
            if has_submission_auto_resume or team.elastic_slots is not None:
                await asyncio.to_thread(
                    sync_live_session_record_flags,
                    workflow,
                    sync_auto_resume=has_submission_auto_resume,
                    auto_resume_configured=has_submission_auto_resume,
                )
    except ValueError as error:
        raise ToolError(f"Task declaration was not accepted: {error}") from error
    task_scope_changed = previous is not None and (
        revision.task_submission.goal.strip() != previous.task_submission.goal.strip()
        or list(revision.task_submission.constraints.stop_conditions)
        != list(previous.task_submission.constraints.stop_conditions)
        or _raw_comment_items(revision.task_submission.task_comments)
        != _raw_comment_items(previous.task_submission.task_comments)
        or dict(revision.task_submission.constraints.common_constraints)
        != dict(previous.task_submission.constraints.common_constraints)
    )
    if task_scope_changed or was_reparse:
        await asyncio.to_thread(
            clear_coordinator_events,
            workflow.session_directory,
            kind="closeout_request",
        )
        clear_hook = getattr(workflow, "clear_pending_closeout_request", None)
        if callable(clear_hook):
            clear_hook()
        else:
            had_pending = workflow.has_pending_closeout_request()
            ckpt = getattr(workflow, "checkpoint", None)
            cleared_any = False
            if ckpt is not None:
                if getattr(ckpt, "pending_closeout_due", False):
                    ckpt.pending_closeout_due = False
                    cleared_any = True
                for field_name in (
                    "pending_closeout_candidate_id",
                    "pending_closeout_stop_condition",
                    "pending_closeout_evidence",
                    "pending_stop_condition",
                    "pending_stop_evidence",
                ):
                    if getattr(ckpt, field_name, None) is not None:
                        setattr(ckpt, field_name, None)
                        cleared_any = True
            if cleared_any or had_pending:
                wf_state: Any = workflow
                if hasattr(wf_state, "_last_closeout_verdict"):
                    wf_state._last_closeout_verdict = (
                        False,
                        "Task specification updated; stale closeout request cleared.",
                    )
                verdict_event = getattr(workflow, "closeout_verdict_event", None)
                if isinstance(verdict_event, asyncio.Event):
                    verdict_event.set()
                workflow.save_checkpoint()
    await asyncio.to_thread(
        record_task_submission_intent,
        workflow.session_directory,
        previous,
        revision,
        task_file=workflow.config.task,
    )
    if task_submission.reference_benchmarks:
        try:
            await asyncio.to_thread(
                write_discovered_landmarks,
                workflow.session_directory,
                task_submission.reference_benchmarks,
            )
        except OSError as error:
            logger.warning(
                "Could not persist discovered reference landmarks for {}: {}",
                workflow.session_directory,
                error,
            )
    try:
        await asyncio.to_thread(
            write_coordinator_register,
            workflow,
            active_state=CoordinatorStep.RESIDENT_WATCH,
            open_watchpoints=tuple(workflow.coordinator_open_watchpoints),
        )
    except (OSError, sqlite3.Error, ValueError) as error:
        logger.warning(
            "Could not refresh coordinator register for {}: {}",
            workflow.session_directory,
            error,
        )
    return previous, revision


def operator_intent_file_path(session_directory: Path) -> Path:
    """Return `<session>/operator_intent.md`."""
    return resolve_session_brief_path(session_directory, OPERATOR_INTENT_FILENAME)


def read_operator_intent_revision(session_directory: Path) -> int:
    """Return the persisted monotonic write counter for runtime `record_operator_intent` updates."""
    state_path = (
        WorkflowRunner.runtime_directory(session_directory) / OPERATOR_INTENT_STATE_FILENAME
    )
    if not state_path.is_file():
        return 0
    with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_revision = payload.get("revision")
            if isinstance(raw_revision, int) and not isinstance(raw_revision, bool):
                return max(0, raw_revision)
    return 0


def coordinator_transcript_paths(session_directory: Path) -> list[str]:
    """Return saved `global/coordinator*` transcript paths on disk for verbatim operator context."""
    from forersi.agent_runtimes.usage.saved_transcript import (
        discover_saved_members,
        list_saved_member_transcript_files,
    )

    paths: list[str] = []
    with suppress(OSError, ValueError):
        for workgroup_name, agent_name in sorted(discover_saved_members(session_directory)):
            if workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME and agent_name.startswith(
                "coordinator"
            ):
                paths.extend(
                    str(path_entry.resolve())
                    for path_entry in list_saved_member_transcript_files(
                        session_directory, workgroup_name, agent_name
                    )
                )
    return paths


def bump_operator_intent_revision(session_directory: Path) -> int:
    """Increment and persist `<session>/runtime/.operator-intent-revision.json`."""
    next_revision = read_operator_intent_revision(session_directory) + 1
    state_path = (
        WorkflowRunner.runtime_directory(session_directory) / OPERATOR_INTENT_STATE_FILENAME
    )
    state_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(state_path, json.dumps({"revision": next_revision}) + "\n")
    return next_revision


_TASK_CHARTER_INTENT_SOURCE_PREFIXES: tuple[str, ...] = (
    "Task requirements (revision #",
    "Active task requirements (revision #",
    "Consolidated active task requirements (revisions #",
    "Coordinator expanded task charter (revision #",
    "Task revision #",
)
_SINGLE_SLOT_INTENT_SOURCES: frozenset[str] = frozenset(
    {
        "Coordinator closeout follow-up",
    }
)


def is_task_charter_intent_source(source_title: str) -> bool:
    """Return whether `source_title` denotes a synthesized task-charter or revision-update block."""
    return source_title.strip().startswith(_TASK_CHARTER_INTENT_SOURCE_PREFIXES)


def _extract_block_user_request_text(body_text: str) -> str:
    """Extract normalized `### User request` body text from a persisted `operator_intent.md` block."""
    marker = "### User request"
    if marker not in body_text:
        return " ".join(body_text.split())
    after = body_text.split(marker, 1)[1]
    next_heading = re.search(r"(?m)^###\s+", after)
    core = after[: next_heading.start()] if next_heading is not None else after
    return " ".join(core.split())


def record_operator_intent(
    session_directory: Path,
    *,
    source: str,
    note: str,
    interpreted_intent: str | None = None,
    expanded_checks: Sequence[str] | None = None,
) -> Path | None:
    """Write or update `<session>/operator_intent.md` in place without stacking multi-revision essays."""
    cleaned = note.strip()
    if not cleaned:
        return None
    existing_path = operator_intent_file_path(session_directory)
    target = resolve_session_brief_path(session_directory, OPERATOR_INTENT_FILENAME, for_write=True)
    target.parent.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    header = (
        "# Task Requirements & Verification Notes\n\n"
        "Single-truth active task charter and durable user directives across sibling surfaces "
        "(historical `submit_task` revisions are archived under `runtime/task/revision_*.json`). "
        "`Coordinator`, `Supervisor`, `Watchdog`, and blind `Checker` keep every requirement "
        "verified against primary on-disk evidence."
    )
    existing = ""
    if existing_path.is_file():
        with suppress(OSError):
            existing = existing_path.read_text(encoding="utf-8")
    preamble, existing_blocks = split_operator_intent_document(existing)
    if not preamble:
        preamble = header

    clean_source = source.strip()
    clean_intent = (interpreted_intent or "").strip()
    clean_checks = [
        item.strip() for item in (expanded_checks or ()) if isinstance(item, str) and item.strip()
    ]
    sections: list[str] = [f"### User request\n\n{cleaned}"]
    if clean_intent:
        sections.append(f"### Underlying goal & context\n\n{clean_intent}")
    if clean_checks:
        bullets = "\n".join(f"- {chk}" for chk in clean_checks)
        sections.append(f"### Expanded checks\n\n{bullets}")
    if not clean_intent or not clean_checks:
        sections.append(
            "### Follow-up checks\n\n"
            "- Carry this requirement across affected sibling surfaces and lifecycle states, and "
            "verify against primary on-disk evidence."
        )
    joined_sections = "\n\n".join(sections).strip()
    normalized_body = " ".join(joined_sections.split())
    new_block = f"## [{stamp}] {clean_source}\n\n{joined_sections}"

    is_charter_revision = is_task_charter_intent_source(clean_source)
    is_single_slot = clean_source in _SINGLE_SLOT_INTENT_SOURCES
    if not is_charter_revision and any(
        " ".join(prev_body.split()) == normalized_body for _, _, prev_body in existing_blocks
    ):
        return target

    kept_blocks: list[str] = []
    replaced = False
    for full_block, prev_source, prev_body in existing_blocks:
        if is_charter_revision and is_task_charter_intent_source(prev_source):
            if not replaced:
                kept_blocks.append(new_block)
                replaced = True
            continue
        if is_charter_revision and prev_source in (
            "User direction request (`Coordinator`)",
            "Task requirement clarification",
        ):
            prior_req = _extract_block_user_request_text(prev_body)
            if prior_req and prior_req in normalized_body:
                continue
        if is_single_slot and prev_source == clean_source:
            if not replaced:
                kept_blocks.append(new_block)
                replaced = True
            continue
        kept_blocks.append(full_block)
    if not replaced:
        kept_blocks.append(new_block)

    if len(kept_blocks) == len(existing_blocks) and all(
        " ".join(new_blk.split("\n", 1)[-1].split()) == " ".join(old_body.split())
        and new_blk.split("\n", 1)[0].partition("] ")[2].strip() == old_source
        for new_blk, (_, old_source, old_body) in zip(kept_blocks, existing_blocks, strict=False)
    ):
        return target

    rendered = "\n\n".join([preamble, *kept_blocks]).rstrip() + "\n"
    write_private_text(target, rendered)
    bump_operator_intent_revision(session_directory)
    return target


async def resume_pool_workflow(workflow: TaskPoolWorkflow) -> TaskRevision:
    """Validate and clear an operator stop on `workflow` before resuming team execution."""
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No accepted task exists yet; call submit_task to start the session.")
    if workflow.task.submissions_closed:
        raise ToolError("This workflow is shutting down and cannot be resumed.")
    if problem := await check_team_backends_ready(workflow):
        raise ToolError(f"Cannot resume workflow: {problem}")
    recorded_stop = workflow.task.recorded_stop
    if recorded_stop is not None:
        if recorded_stop.cause == "operator":
            workflow.task.clear_stop()
        else:
            raise ToolError(
                f"{recorded_stop.reason} Update constraints.time_budget, constraints.token_budget, "
                "constraints.cost_budget, or constraints.stop_conditions with submit_task to continue."
            )
    return revision


def stop_pool_workflow(
    workflow: TaskPoolWorkflow,
    reason: str,
    *,
    finish_task: bool = False,
) -> dict[str, object]:
    """Pause (`finish_task=False`) or conclude (`finish_task=True`) `workflow` from Coordinator."""
    if workflow.shutting_down:
        return {"stopping": True, "mode": "finished" if finish_task else "paused"}
    mode = workflow.request_operator_stop(reason, finish_task=finish_task)
    return {"stopping": True, "mode": mode, "reason": reason}


def sync_live_session_record_flags(
    workflow: TaskPoolWorkflow,
    *,
    sync_auto_resume: bool = True,
    auto_resume_configured: bool = False,
) -> None:
    """Persist `auto_resume_on_quota_reset` and `elastic_slots` into `runtime/workflow.json` and sync helpers."""
    # Break import cycle with quota_recovery -> workflow_runtimes.
    from forersi.workflow_runtimes.handoffs.quota_recovery import (
        spawn_detached_host_guardian,
        stop_detached_recovery_helpers,
    )

    updates: dict[str, object] = {"elastic_slots": workflow.config.elastic_slots}
    if sync_auto_resume:
        updates["auto_resume_on_quota_reset"] = workflow.config.auto_resume_on_quota_reset
        if auto_resume_configured or workflow.config.auto_resume_on_quota_reset:
            updates["auto_resume_configured"] = True
    WorkflowRunner.update_session_record_fields(workflow.session_directory, updates)
    if sync_auto_resume:
        if workflow.config.auto_resume_on_quota_reset and not workflow.standby:
            spawn_detached_host_guardian(
                workflow.session_directory.name,
                workflow.session_directory,
            )
        elif not workflow.config.auto_resume_on_quota_reset:
            stop_detached_recovery_helpers(workflow.session_directory)


def format_task_comments(raw_comments: Sequence[str] | str | None) -> str:
    """Normalize `TaskSubmission.task_comments` (`list[str]`) into clean Markdown bullet lines."""
    if isinstance(raw_comments, str):
        return raw_comments.strip()
    if not raw_comments:
        return ""
    lines = [
        comment.strip() for comment in raw_comments if isinstance(comment, str) and comment.strip()
    ]
    return "\n".join(f"- {line}" for line in lines)


def _raw_comment_items(raw_comments: Sequence[str] | str | None) -> list[str]:
    """Return non-empty stripped comment items preserving exact verbatim user wording."""
    if isinstance(raw_comments, str):
        cleaned = raw_comments.strip()
        return [cleaned] if cleaned else []
    if not raw_comments:
        return []
    return [
        comment.strip() for comment in raw_comments if isinstance(comment, str) and comment.strip()
    ]


def _uncovered_source_task_clauses(
    raw_task_text: str,
    *,
    covered_text: str,
) -> str:
    """Return verbatim paragraphs from `raw_task_text` not already present in `covered_text`."""
    normalized_covered = " ".join(covered_text.split())
    uncovered_paragraphs: list[str] = []
    seen_norm: set[str] = set()
    for paragraph in re.split(r"\n\s*\n", raw_task_text.strip()):
        cleaned = paragraph.strip()
        if not cleaned:
            continue
        norm_para = " ".join(cleaned.split())
        if not norm_para or norm_para in seen_norm or norm_para in normalized_covered:
            continue
        seen_norm.add(norm_para)
        uncovered_paragraphs.append(cleaned)
    return "\n\n".join(uncovered_paragraphs).strip()


def record_task_submission_intent(
    session_directory: Path,
    previous: TaskRevision | None,
    current: TaskRevision,
    *,
    task_file: Path | None = None,
) -> None:
    """Synthesize one active single-truth task charter in `operator_intent.md`.

    Replaces prior `Task requirements (revision #...)` / `Task revision #...` blocks in place so
    multi-wave revisions (`revision_1..N`, archived in `runtime/task/revision_*.json`) never stack
    duplicate multi-version essays into `operator_intent.md`, while retaining any verbatim
    `--task` clauses not already covered in `goal` or `task_comments` for blind `Checker` audits.
    """
    submission = current.task_submission
    current_comment_items = list(dict.fromkeys(_raw_comment_items(submission.task_comments)))
    if previous is not None:
        prev_sub = previous.task_submission
        prev_comment_items = list(dict.fromkeys(_raw_comment_items(prev_sub.task_comments)))
        if (
            submission.goal.strip() == prev_sub.goal.strip()
            and current_comment_items == prev_comment_items
            and list(submission.constraints.stop_conditions)
            == list(prev_sub.constraints.stop_conditions)
            and dict(submission.constraints.common_constraints)
            == dict(prev_sub.constraints.common_constraints)
        ):
            return

    goal_text = submission.goal.strip()
    normalized_goal = " ".join(goal_text.split())
    deduped_comments = [
        item for item in current_comment_items if " ".join(item.split()) not in normalized_goal
    ]
    comments_markdown = format_task_comments(deduped_comments)
    covered_charter_text = "\n\n".join(part for part in (goal_text, comments_markdown) if part)

    source_candidates: list[tuple[str, Path]] = []
    if task_file is not None:
        expanded_task_file = task_file.expanduser()
        source_candidates.append((expanded_task_file.name, expanded_task_file))
    portable_source = (
        WorkflowRunner.runtime_directory(session_directory) / "task" / "source_task.md"
    )
    source_candidates.append((portable_source.name, portable_source))

    uncovered_source_label = ""
    uncovered_source_text = ""
    for label, candidate_path in source_candidates:
        if not candidate_path.is_file():
            continue
        with suppress(OSError, UnicodeDecodeError):
            raw_task_text = candidate_path.read_text(encoding="utf-8", errors="replace").strip()
            if raw_task_text:
                uncovered_source_label = label
                uncovered_source_text = _uncovered_source_task_clauses(
                    raw_task_text,
                    covered_text=covered_charter_text,
                )
                break

    raw_parts: list[str] = []
    if goal_text:
        raw_parts.append(f"Goal:\n{goal_text}")
    if uncovered_source_text:
        raw_parts.append(
            f"Original task file clauses (`{uncovered_source_label}`):\n{uncovered_source_text}"
        )

    interpreted_parts: list[str] = []
    if comments_markdown:
        interpreted_parts.append(comments_markdown)
    if submission.constraints.stop_conditions:
        joined_stops = "; ".join(
            str(s).strip() for s in submission.constraints.stop_conditions if str(s).strip()
        )
        if joined_stops:
            interpreted_parts.append(f"Stop conditions: {joined_stops}")
    if submission.constraints.common_constraints:
        joined_common = "; ".join(
            f"{k}={v}"
            for k, v in submission.constraints.common_constraints.items()
            if str(k).strip()
        )
        if joined_common:
            interpreted_parts.append(f"Common invariants: {joined_common}")
    if raw_parts or interpreted_parts:
        record_operator_intent(
            session_directory,
            source=f"Task requirements (revision #{current.revision_number})",
            note="\n\n".join(raw_parts) if raw_parts else (goal_text or comments_markdown),
            interpreted_intent="\n".join(interpreted_parts) if interpreted_parts else None,
        )


def format_operator_steering_directive(
    note: str,
    *,
    interpreted_intent: str | None = None,
    expanded_checks: Sequence[str] | None = None,
) -> str:
    """Combine a verbatim user note with optional interpreted intent and concrete checks."""
    parts = [note.strip()]
    if interpreted_intent and interpreted_intent.strip():
        parts.append(interpreted_intent.strip())
    if expanded_checks:
        checks = [c.strip() for c in expanded_checks if c and c.strip()]
        if checks:
            parts.append("Make sure we cover: " + "; ".join(checks))
    return "\n".join(part for part in parts if part).strip()


async def rotate_coordinator_session(*, coordinator: BaseCoordinatorAgent) -> dict[str, object]:
    """Refresh this Coordinator conversation losslessly after explicit user confirmation."""
    return coordinator.request_operator_confirmed_rotation()
