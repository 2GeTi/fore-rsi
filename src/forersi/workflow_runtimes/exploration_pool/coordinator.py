# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared user-facing `BaseCoordinatorAgent` entry agent for `TaskPoolWorkflow` subclasses.

Owns entry-pane tool registration (`resume_workflow`, `stop_workflow`,
`rotate_coordinator_session`, and resident state-graph settlement tools), `--task` startup intake
with zero-LLM environment pre-verification, quota failover recovery, and operator-confirmed
lossless conversation rotation.
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.paths import safe_expanduser
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import (
    CoordinatorStep,
    write_coordinator_register,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import record_operator_intent
from forersi.workflow_runtimes.exploration_pool.task import check_team_backends_ready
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
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls
from forersi.workflow_runtimes.workgroup import Workgroup

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "BaseCoordinatorAgent",
]

_MAX_INLINE_STARTUP_TASK_BYTES = 24_576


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
        tools = [register_agent_tool(tool, workflow=workflow) for tool in coordinator_tools]
        for builtin_tool in (self.resume_workflow, self.stop_workflow):
            if not any(existing.__name__ == builtin_tool.__name__ for existing in tools):
                tools.append(register_agent_tool(builtin_tool, workflow=workflow))
        if not any(
            existing.__name__ == self.rotate_coordinator_session.__name__ for existing in tools
        ):
            tools.append(register_agent_tool(self.rotate_coordinator_session))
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
        """Validate, clear any operator stop, and resume a paused, stopped, or standby session."""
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
                    f"{recorded_stop.reason} Update constraints.time_budget, "
                    "constraints.token_budget, constraints.cost_budget, or "
                    "constraints.stop_conditions with submit_task to continue."
                )
        await workflow.activate_from_coordinator()
        workflow.on_coordinator_resumed()
        return {
            "resumed": True,
            "revision_number": revision.revision_number,
            "resumed_revision_number": revision.revision_number,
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
        if workflow.shutting_down:
            return {"stopping": True, "mode": "finished" if finish_task else "paused"}
        mode = workflow.request_operator_stop(cleaned, finish_task=finish_task)
        return {"stopping": True, "mode": mode, "reason": cleaned}

    async def rotate_coordinator_session(self) -> dict[str, object]:
        """Refresh this Coordinator conversation losslessly after explicit user confirmation."""
        return self.request_operator_confirmed_rotation()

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
        for raw_path in (p.strip() for p in (inspected_primary_paths or ()) if p and p.strip()):
            resolved = safe_expanduser(raw_path)
            if resolved is None:
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )
            if not resolved.is_absolute():
                resolved = (self.workflow.session_directory / resolved).resolve()
            if not resolved.exists():
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )
        if not approved and not cleaned_directions:
            cleaned_directions = [cleaned_summary]
        verdict_tag = "approved" if approved else "rejected_for_followup"
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
        self.workflow.coordinator_decision_log.append(
            f"[{stamp}] VERIFY_CLOSEOUT ({verdict_tag}): {cleaned_summary}"
        )
        result = await self.workflow.apply_coordinator_closeout_verdict(
            approved=bool(approved),
            summary=cleaned_summary,
            followup_directions=cleaned_directions,
        )
        write_coordinator_register(
            self.workflow,
            active_state=CoordinatorStep.VERIFY_CLOSEOUT,
            recent_decisions=tuple(self.workflow.coordinator_decision_log),
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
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
                if (wall_now - path.stat().st_mtime) < self.ROTATION_QUIET_SETTLE_SECONDS:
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
        shared_dir = self.workflow.shared_directory
        verified: list[VerifiedFact] = []
        intent_file = shared_dir / "operator_intent.md"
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
            recent_decisions=tuple(self.workflow.coordinator_decision_log),
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
        if coord_reg.is_file():
            verified.append(
                VerifiedFact(
                    source=str(coord_reg),
                    fact="Persistent Coordinator working register across shifts (charter, budget, decisions, open watchpoints).",
                )
            )
        return Turn1Briefing(
            kind="boundary",
            clarified_stage_goal=(
                "Seamless operator-confirmed Coordinator session continuation. Use the verbatim "
                "chronological user prompts, recent visible dialogue window, and live session "
                "ledgers below as your authoritative state anchor so completed earlier requests "
                "are distinguished from active open threads."
            ),
            applicable_principles=(
                "Preserve natural partnership continuity and exact user preferences without "
                "repeating already-answered setup questions.",
                "Decode true user value into `shared/operator_intent.md` and answer status "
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
        """Include both `shared/operator_intent.md` and `coordinator_register.md` on store recovery."""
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
                await self.workflow.record_member_turn_usage_async(self)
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
                "Your Coordinator conversation was refreshed on user confirmation. Read the "
                "Dimension-1 immediate shift heritage file (and Dimension-2 cumulative seat "
                "lineage file when multi-shift) listed at the top of your Turn-1 briefing in full "
                "via `read_file`, verify `shared/operator_intent.md` and your Coordinator "
                "register on disk, and post one short natural sentence letting the user know the "
                "refreshed window is ready.",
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
        startup_intake_block = await asyncio.to_thread(
            _build_startup_intake_context,
            startup_task_file,
            session_directory=self.workflow.session_directory,
            working_directory=self.workflow.working_directory,
            default_harness=canonical_harness_name(self.workflow.default_agent_config.harness),
            default_model=effective_entry_model,
            default_effort=effective_entry_effort,
            entry_model=self.workflow.config.entry_model,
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
                    {"startup_task_file": str(startup_task_file)},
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
                            async with self.sync_runtime_system_prompt_across_reset():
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

    def _finalize_coordinator_settlement(
        self,
        step: CoordinatorStep,
        log_label: str,
        cleaned_summary: str,
    ) -> None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
        self.workflow.coordinator_decision_log.append(f"[{stamp}] {log_label}: {cleaned_summary}")
        write_coordinator_register(
            self.workflow,
            active_state=step,
            recent_decisions=tuple(self.workflow.coordinator_decision_log),
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
        self.workflow.save_checkpoint()


def _build_startup_intake_context(
    startup_task_file: Path,
    *,
    session_directory: Path | None = None,
    working_directory: Path,
    default_harness: str,
    default_model: str | None,
    default_effort: str | None,
    entry_model: str | None = None,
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
        else "harness native default (`AgentAllocation.model` is required in `submit_task`: pick an exact canonical slug from a healthy signed-in family below)"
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
