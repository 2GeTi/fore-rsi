# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared 3-role (`Coordinator` + `Lead` + blind `Checker`) workflow runtime and checkpointing.

Workflows built around one continuous warm lead role paired with an independent blind `Checker`
(such as `RsiDefaultWorkflow` with `Supervisor` + `Checker` and `ForersiMaintainWorkflow` with
`Maintainer` + `Checker`) share the same standby/resume lifecycle, cross-vendor model diversification, quota
failover, steering inbox buffering, and crash-safe `checkpoint.json` persistence on top of
`TaskPoolWorkflow`. `LeadCheckerPoolWorkflow` owns those mechanics in one workflow-neutral base
class so concrete workflows only implement their domain tools, prompts, and subflow decisions.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from jinja2 import TemplateError
from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_allocation_model,
)
from forersi.agent_runtimes.usage.saved_transcript import (
    discover_saved_members,
    list_saved_member_transcript_files,
)
from forersi.agent_runtimes.usage.store import (
    parse_member_seat_and_generation,
    resolve_canonical_member_target,
)
from forersi.config import WorkflowConfig
from forersi.sessions.location import rebase_session_internal_path
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts, render_prompt_from_dirs
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.base_workflow import redact_worker_budget_figures
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import (
    run_resident_coordinator_loop,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskStop, TaskSubmission
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import (
    BaseCoordinatorAgent,
    TaskPoolWorkflow,
    commit_coordinator_task_submission,
    format_operator_steering_directive,
    record_operator_intent,
    resolve_coordinator_task_submission,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    HandoffSection,
    Turn1Briefing,
    VerifiedFact,
    archive_unspawned_member_retirement,
    build_default_boundary_briefing,
    check_boundary_rotation_due,
    finalize_quota_failover_handoff,
    prepare_quota_failover_successor,
    retire_agent_onto_successor_seat,
    utf8_clip,
)
from forersi.workflow_runtimes.handoffs.roster import reconcile_checkpoint_seat_rosters
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    AgentTransientTurnError,
    AgentTurnError,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    is_wall_clock_turn_timeout,
)
from forersi.workflow_runtimes.knowledge.shared_docs import SharedDocs
from forersi.workflow_runtimes.monitoring.member_snapshot import build_saved_member_state_entry
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.monitoring.status_header import write_workflow_telemetry_summary
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.runtime.agent_scheduler import (
    AgentAllocation,
    AllocationProfileTuple,
    ModelSettings,
    infer_model_family,
)
from forersi.workflow_runtimes.runtime.run_settlement import (
    drain_tasks_uncancelled,
    run_teardown_sequence,
)
from forersi.workflow_runtimes.state_graph import StepModelValidator
from forersi.workflow_runtimes.types import BASELINE_ID, WorkflowState
from forersi.workflow_runtimes.workgroup import InboxNoticeCheckpoint, Workgroup
from forersi.workflow_runtimes.workspaces.reclamation import reclaim_retired_workspaces

CHECKERS_WORKGROUP_NAME = "checkers"
CHECKPOINT_FILENAME = "checkpoint.json"

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow",
    "ResumableCycleSession",
    "load_pool_checkpoint",
    "pool_checkpoint_path",
    "save_pool_checkpoint",
    "steer_lead_member_tool",
    "submit_lead_checker_task",
]


class LeadCheckerCheckpoint(BaseModel):
    """Base durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="forbid")

    agent_name_counters: dict[str, int] = Field(default_factory=dict)
    coordinator_name: str | None = None
    checker_name: str | None = None
    workgroup_members: dict[str, list[str]] | None = None
    pending_feedback: str | None = None
    pending_wake_reasons: list[str] = Field(default_factory=list)
    pending_agent_inboxes: dict[str, list[InboxNoticeCheckpoint]] = Field(default_factory=dict)
    retired_records: dict[str, list[str]] = Field(default_factory=dict)
    steering_revision: int = 0
    pending_cycle_state: dict[str, object] = Field(default_factory=dict)
    pending_closeout_candidate_id: str | None = None
    pending_closeout_stop_condition: str | None = None
    pending_closeout_evidence: str | None = None
    pending_closeout_due: bool = False
    coordinator_decision_log: list[str] = Field(default_factory=list)
    coordinator_open_watchpoints: list[str] = Field(default_factory=list)
    prenode_settled_at_elapsed: float = 0.0


class LeadCheckerPoolWorkflow[
    CheckpointT: LeadCheckerCheckpoint,
    LeadT: BaseAgent = Any,
    CheckerT: BaseAgent = Any,
](TaskPoolWorkflow):
    """Shared lifecycle for 3-role `Coordinator` + continuous `Lead` + blind `Checker` workflows.

    Execution lifecycle:
        `run` --> `run_workflow`:
            restore `checkpoint.json` (recovering interrupted `pending_confirmation` items)
                --> `start_coordinator_or_standby` + spawn stop/resume/report watchers
                --> `wait_until_active` & `TaskRevision` intake
                --> race `run_lead_subflow(workspace_id)` against `wait_for_terminal_stop()`
                --> `after_lead_subflow()` cleanup hook
                --> settle `STOPPED` (budget/operator pause) or `COMPLETED` (`retire_active_candidates`)
        [recoverable `AgentTurnError`] --> pause resumably (`WorkflowState.STOPPED`) & flush `report.md`
    """

    checkpoint_cls: ClassVar[type[LeadCheckerCheckpoint]]
    coordinator_role_cls: ClassVar[type[BaseCoordinatorAgent]]
    lead_role_cls: ClassVar[type[BaseAgent]]
    checker_role_cls: ClassVar[type[BaseAgent]]
    lead_workgroup_name: ClassVar[str]
    checker_workgroup_name: ClassVar[str] = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field: ClassVar[str]
    session_concluded_reason: ClassVar[str] = "Workflow session concluded."
    supports_progress_charts: ClassVar[bool] = False

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize `TaskPoolWorkflow` stores, typed `checkpoint`, and `operator_interrupt`."""
        self.attached_parent: TaskPoolWorkflow | None = None
        self.parent_prompts_dirs: tuple[Path, ...] = ()
        self._cached_target_shared_docs: tuple[Path, SharedDocs] | None = None
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.checkpoint: CheckpointT = cast("CheckpointT", self.checkpoint_cls())
        self.operator_interrupt = asyncio.Event()
        self.closeout_verdict_event = asyncio.Event()
        self._last_closeout_verdict: tuple[bool, str] | None = None
        self._preferred_role_settings: dict[str, tuple[ModelSettings, AllocationProfileTuple]] = {}

    def release_unowned_empty_exploration_pool(self) -> None:
        """Avoid leaving an empty local `lineage.sqlite3` inside sidecars that do not own a pool."""
        local_dir = (self.session_directory / EXPLORATIONS_DIR_NAME).resolve()
        local_db = local_dir / EXPLORATION_DB_FILENAME
        is_local_pool = self.exploration_pool.database_path.resolve() == local_db
        if is_local_pool and not self.exploration_pool.read_only and local_db.is_file():
            is_empty = False
            with suppress(OSError, ValueError):
                is_empty = self.exploration_pool.is_empty()
            if is_empty:
                for suffix in ("", "-wal", "-shm"):
                    with suppress(OSError):
                        Path(f"{local_db}{suffix}").unlink(missing_ok=True)
                with suppress(OSError):
                    if local_dir.is_dir() and not any(local_dir.iterdir()):
                        local_dir.rmdir()
        if is_local_pool and not local_db.is_file() and not self.exploration_pool.read_only:
            self.exploration_pool = ExplorationPool(
                self.session_directory,
                read_only=True,
                elapsed_clock=lambda: self.task.elapsed_seconds,
            )
            self.exploration_pool.on_update = self.request_report_refresh

    def resolve_target_session_dir(self) -> Path | None:
        """Return the primary target session directory monitored or curated by this workflow."""
        return self.session_directory.resolve()

    def target_shared_docs(self) -> SharedDocs:
        """Return `SharedDocs` bound to `attached_parent` or `resolve_target_session_dir()`."""
        if self.attached_parent is not None:
            return self.attached_parent.shared_docs
        target_dir = self.resolve_target_session_dir()
        if target_dir is None or target_dir.resolve() == self.session_directory.resolve():
            return self.shared_docs
        resolved_target = target_dir.resolve()
        if (
            self._cached_target_shared_docs is None
            or self._cached_target_shared_docs[0] != resolved_target
        ):
            self._cached_target_shared_docs = (resolved_target, SharedDocs(resolved_target))
        return self._cached_target_shared_docs[1]

    @abstractmethod
    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the continuous lead-role + blind `Checker` domain loop while the session is active."""

    async def after_lead_subflow(self) -> None:
        """Run optional cleanup (such as stopping managed inner sessions) when `run_lead_subflow` exits."""

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Return workflow-specific `checkpoint` field resets applied on offline terminal stop."""
        return {}

    def recover_interrupted_confirmation_status(self, item: ExplorationItem) -> str:
        """Choose the status restored when `item` was left in `'pending_confirmation'` at crash/pause."""
        _ = item
        return "exploring"

    def after_checkpoint_restored(self) -> None:
        """Run optional workflow-specific state sync after `restore_saved_checkpoint` completes."""
        self.coordinator_decision_log = list(self.checkpoint.coordinator_decision_log)
        self.coordinator_open_watchpoints = list(self.checkpoint.coordinator_open_watchpoints)

    def mark_prenode_cycle_settled(self) -> None:
        """Advance the deterministic watermark marking completion of an unbound pre-node cycle."""
        self.checkpoint.prenode_settled_at_elapsed = max(
            float(self.checkpoint.prenode_settled_at_elapsed),
            round(float(self.task.elapsed_seconds), 3),
        )

    def has_pending_closeout_request(self) -> bool:
        """Return `True` when a Lead/Checker closeout is persisted and awaiting `VERIFY_CLOSEOUT`."""
        return bool(self.checkpoint.pending_closeout_due and self.task.recorded_stop is None)

    def pending_closeout_candidate_id(self) -> str | None:
        """Return the exploration item ID currently awaiting `VERIFY_CLOSEOUT`, if any."""
        return self.checkpoint.pending_closeout_candidate_id

    def describe_pending_closeout_request(self) -> str:
        """Return the persisted closeout evidence summary for `VERIFY_CLOSEOUT` after resume."""
        ev = (self.checkpoint.pending_closeout_evidence or "").strip()
        cond = (self.checkpoint.pending_closeout_stop_condition or "").strip()
        prefix = f"Stop condition `{cond}`: " if cond else "Open-ended closeout confirmation: "
        return prefix + (ev or "Verify deliverables on disk against `shared/operator_intent.md`.")

    def enqueue_coordinator_followup_directions(
        self,
        directions: Sequence[str],
        *,
        source_summary: str = "",
    ) -> None:
        """Feed resident `Coordinator` follow-up directions into `checkpoint.pending_feedback`."""
        cleaned = [d.strip() for d in directions if d and d.strip()]
        if not cleaned:
            return
        bullet_block = cleaned[0] if len(cleaned) == 1 else "\n".join(f"- {d}" for d in cleaned)
        lead_in = f"{source_summary.strip().rstrip('.')}:" if source_summary.strip() else ""
        combined = f"{lead_in}\n{bullet_block}" if lead_in else bullet_block
        existing = (self.checkpoint.pending_feedback or "").strip()
        self.checkpoint.pending_feedback = (
            f"{existing}\n\n{combined}".strip() if existing else combined
        )
        self.checkpoint.pending_wake_reasons.append("coordinator_followup_direction")
        self.operator_interrupt.set()

    async def apply_coordinator_closeout_verdict(
        self,
        *,
        approved: bool,
        summary: str,
        followup_directions: Sequence[str] = (),
    ) -> dict[str, object]:
        """Settle `VERIFY_CLOSEOUT` and wake the in-loop `await_coordinator_closeout_verdict` caller."""
        stop_cond = self.checkpoint.pending_closeout_stop_condition
        prior_evidence = (self.checkpoint.pending_closeout_evidence or "").strip()
        self.checkpoint.pending_closeout_due = False
        self.checkpoint.pending_closeout_candidate_id = None
        self.checkpoint.pending_closeout_stop_condition = None
        self.checkpoint.pending_closeout_evidence = None
        self.checkpoint.coordinator_decision_log = list(self.coordinator_decision_log)
        self.checkpoint.coordinator_open_watchpoints = list(self.coordinator_open_watchpoints)

        if approved:
            if self.task.recorded_stop is None:
                rev = self.task.current_task
                merged_evidence = (
                    f"{prior_evidence}\nCoordinator closeout verification: {summary}".strip()
                    if prior_evidence
                    else summary
                )
                self.task.record_stop(
                    TaskStop(
                        cause="condition",
                        reason=stop_cond if stop_cond else "Coordinator verified final closeout",
                        revision_number=rev.revision_number if rev is not None else 1,
                        evidence=merged_evidence,
                    )
                )
            feedback_text = summary
        else:
            cleaned_dirs = [d.strip() for d in followup_directions if d and d.strip()]
            dir_text = "\n".join(f"- {d}" for d in cleaned_dirs) if cleaned_dirs else f"- {summary}"
            feedback_text = (
                f"Hold off on closing out the session yet — {summary}\n"
                f"Please finish these items before closing out:\n{dir_text}"
            )
            existing = (self.checkpoint.pending_feedback or "").strip()
            self.checkpoint.pending_feedback = (
                f"{existing}\n\n{feedback_text}".strip() if existing else feedback_text
            )
            self.checkpoint.pending_wake_reasons.append("coordinator_closeout_rejected")

        self._last_closeout_verdict = (approved, feedback_text)
        self.save_checkpoint()
        self.publish_agent_states()
        self.closeout_verdict_event.set()
        return {"approved": approved, "summary": summary}

    async def await_coordinator_closeout_verdict(
        self,
        *,
        candidate_id: str | None,
        stop_condition: str | None,
        evidence: str,
        summary: str,
    ) -> tuple[bool, str]:
        """Request `VERIFY_CLOSEOUT` in-place inside `run_lead_subflow` without killing managed inner sessions."""
        if not self.is_resident_coordinator_enabled() or self.coordinator is None:
            if self.task.recorded_stop is None:
                rev = self.task.current_task
                self.task.record_stop(
                    TaskStop(
                        cause="condition",
                        reason=stop_condition
                        if stop_condition
                        else "Workflow deliverable verified",
                        revision_number=rev.revision_number if rev is not None else 1,
                        evidence=evidence,
                    )
                )
            return True, evidence

        self.closeout_verdict_event.clear()
        self._last_closeout_verdict = None
        if not self.checkpoint.pending_closeout_due:
            self.checkpoint.pending_closeout_candidate_id = candidate_id
            self.checkpoint.pending_closeout_stop_condition = stop_condition
            self.checkpoint.pending_closeout_evidence = evidence
            self.checkpoint.pending_closeout_due = True
            self.save_checkpoint()
        self.publish_agent_states()
        self.emit_coordinator_event(
            kind="closeout_request",
            source=self.workflow_name,
            candidate_id=self.checkpoint.pending_closeout_candidate_id,
            coalesce_key="active_closeout",
            summary=summary,
        )

        verdict_wait = asyncio.create_task(self.closeout_verdict_event.wait())
        stop_req_wait = asyncio.create_task(self.stop_requested.wait())
        task_stop_wait = asyncio.create_task(self.task.wait_for_stop())
        try:
            await asyncio.wait(
                {verdict_wait, stop_req_wait, task_stop_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for waiter in (verdict_wait, stop_req_wait, task_stop_wait):
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(
                verdict_wait, stop_req_wait, task_stop_wait, return_exceptions=True
            )

        if self._last_closeout_verdict is not None:
            return self._last_closeout_verdict
        if self.task.recorded_stop is not None:
            return True, self.task.recorded_stop.reason
        return False, "Closeout verification interrupted before verdict."

    def extra_retire_cleanup(self) -> None:
        """Run optional workflow-specific state resets during `retire_active_candidates`."""

    # ------------------------------------------------------------------
    # Top-level session validation, offline stop, and active execution
    # ------------------------------------------------------------------

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores and `checkpoint.json` schema compatibility."""
        super().validate_saved_session(session_directory)
        try:
            load_pool_checkpoint(session_directory, cls.checkpoint_cls)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error

    @classmethod
    def _reset_paused_stop_checkpoint(cls, session_directory: Path) -> None:
        saved_checkpoint = load_pool_checkpoint(session_directory, cls.checkpoint_cls)
        save_pool_checkpoint(
            session_directory,
            saved_checkpoint.model_copy(
                update={
                    **cls.extra_paused_checkpoint_reset(),
                    "pending_feedback": None,
                    "pending_wake_reasons": [],
                    "pending_agent_inboxes": {},
                    "pending_cycle_state": {},
                }
            ),
        )

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize allocations so both `lead_role_cls` and `checker_role_cls` hold active quota."""
        lead_role = self.lead_role_cls.role_name
        checker_role = self.checker_role_cls.role_name
        coordinator_role = self.coordinator_role_cls.role_name
        normalized = {
            name: list(allocations)
            for name, allocations in roles.items()
            if name != coordinator_role
            and (name in self.agent_roles or name in self.companion_role_names)
        }
        lead_allocations = [
            allocation for allocation in normalized.get(lead_role, ()) if allocation.quota != 0
        ]
        checker_allocations = [
            allocation for allocation in normalized.get(checker_role, ()) if allocation.quota != 0
        ]
        default_harness = canonical_harness_name(self.default_agent_config.harness)

        def alloc_family(alloc: AgentAllocation) -> str:
            return infer_model_family(
                canonical_harness_name(alloc.harness)
                if alloc.harness is not None
                else default_harness,
                alloc.model,
            )

        active_donors = [
            alloc for allocs in normalized.values() for alloc in allocs if alloc.quota != 0
        ]
        avoid_opus = "rsi" in (self.workflow_name or "").lower()
        eligible_donors = [
            a for a in active_donors if not (avoid_opus and "opus" in (a.model or "").lower())
        ] or active_donors
        if not checker_allocations and lead_allocations:
            lead_fam = alloc_family(lead_allocations[0])
            chosen = next(
                (a for a in eligible_donors if alloc_family(a) != lead_fam),
                lead_allocations[0],
            )
            normalized[checker_role] = [
                chosen.model_copy(
                    update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
                )
            ]
        elif (
            checker_role != lead_role
            and checker_allocations
            and lead_allocations
            and len({alloc_family(a) for a in lead_allocations}) == 1
            and {alloc_family(a) for a in checker_allocations}
            <= {alloc_family(lead_allocations[0])}
        ):
            lead_fam = alloc_family(lead_allocations[0])
            cross_donor = next(
                (a for a in eligible_donors if alloc_family(a) != lead_fam),
                None,
            )
            if cross_donor is not None:
                preserved_quota = (
                    "unlimited"
                    if any(a.quota == "unlimited" for a in checker_allocations)
                    else max(1, sum(int(a.quota) for a in checker_allocations))
                )
                normalized[checker_role] = [
                    cross_donor.model_copy(
                        update={
                            "quota": preserved_quota,
                            "specialty": "",
                            "skills": (),
                            "knowledge": (),
                        }
                    ),
                    *[a.model_copy(update={"quota": 0}) for a in checker_allocations],
                ]
        elif not lead_allocations and checker_allocations:
            checker_fam = alloc_family(checker_allocations[0])
            chosen = next(
                (a for a in active_donors if alloc_family(a) != checker_fam),
                checker_allocations[0],
            )
            normalized[lead_role] = [
                chosen.model_copy(
                    update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
                )
            ]
        elif not lead_allocations and not checker_allocations:
            donor = active_donors[0] if active_donors else None
            if donor is not None:
                fallback = donor.model_copy(
                    update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
                )
                cross_donor = next(
                    (a for a in active_donors if alloc_family(a) != alloc_family(fallback)),
                    fallback,
                )
                checker_fb = cross_donor.model_copy(
                    update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
                )
            else:
                fallback_model = self.config.entry_model or default_harness_allocation_model(
                    self.config.harness_or_default,
                    session_directory=self.session_directory,
                )
                allocation_kwargs: dict[str, object] = {
                    "model": fallback_model,
                    "effort": (
                        self.config.entry_effort
                        or default_effort_for_harness_model(
                            self.config.harness_or_default,
                            fallback_model,
                            session_directory=self.session_directory,
                        )
                    ),
                    "quota": 1,
                }
                if self.config.harness in ("pi", "codex", "claude", "agy", "antigravity"):
                    allocation_kwargs["harness"] = self.config.harness
                fallback = AgentAllocation.model_validate(allocation_kwargs)
                checker_fb = fallback
            normalized[lead_role] = [fallback]
            normalized[checker_role] = [checker_fb]

        if checker_role != lead_role and checker_role in normalized:
            checker_list = list(normalized[checker_role])
            seen_checker_keys = {
                (
                    canonical_harness_name(a.harness) if a.harness is not None else default_harness,
                    a.model,
                    a.effort,
                )
                for a in checker_list
            }
            for donor_role, donor_allocs in normalized.items():
                if donor_role == checker_role:
                    continue
                for donor in donor_allocs:
                    if donor.quota == 0:
                        continue
                    donor_key = (
                        canonical_harness_name(donor.harness)
                        if donor.harness is not None
                        else default_harness,
                        donor.model,
                        donor.effort,
                    )
                    if donor_key in seen_checker_keys:
                        continue
                    seen_checker_keys.add(donor_key)
                    checker_list.append(
                        donor.model_copy(
                            update={
                                "quota": 0,
                                "specialty": "",
                                "skills": (),
                                "knowledge": (),
                            }
                        )
                    )
            normalized[checker_role] = checker_list
        return normalized

    def team_graph_metadata(self) -> dict[str, object]:
        """Expose `pool_queues` and `active_links` for `Work progress -> Agent team`."""
        pending_ids = [
            f"#{item.exploration_id}"
            for item in self.exploration_pool.list()
            if item.exploration_id is not None and item.status == "pending_confirmation"
        ]
        checker_group = self.workgroups.workgroups_by_name.get(self.checker_workgroup_name)
        checker_running = bool(
            checker_group is not None
            and any(
                member.state == AgentState.RUNNING
                for member in tuple(checker_group.agents.values())
            )
        )
        meta: dict[str, object] = {}
        if self.has_owned_exploration_pool():
            meta["authored_workgroups"] = [self.lead_workgroup_name]
        if pending_ids:
            meta["pool_queues"] = {self.checker_workgroup_name: pending_ids}
        if (
            pending_ids or checker_running
        ) and self.lead_workgroup_name != self.checker_workgroup_name:
            meta["active_links"] = [
                {
                    "from_workgroup": self.lead_workgroup_name,
                    "to_workgroup": self.checker_workgroup_name,
                }
            ]
        return meta

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume recovery, and `run_lead_subflow`."""
        if not self.has_owned_exploration_pool():
            self.release_unowned_empty_exploration_pool()
        if self.resume or self.standby:
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.apply_saved_task_quotas(self.task.current_task)
            self.restore_saved_checkpoint()
        if self.shutting_down or self.stop_requested.is_set():
            if not self.standby and (
                self.task.should_stop or self.operator_pause_reason is not None
            ):
                await self.after_lead_subflow()
                return WorkflowState.STOPPED
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        needs_operator_update = (
            bool(workspace_id)
            and self.subworkflow_pane_prefix is None
            and self.resume
            and not self.standby
            and (
                self.task.recorded_stop is not None
                or self.prior_state == WorkflowState.COMPLETED
                or (self.task.current_task is None and self.config.task is None)
            )
        )
        self.can_clear_task_stop = bool(self.resume or self.standby)

        has_interactive_subworkflow_coordinator = bool(
            workspace_id and self.checkpoint.coordinator_name
        )
        skip_subworkflow_coordinator = (
            not self.is_resident_coordinator_enabled()
            and (not workspace_id or self.subworkflow_pane_prefix is not None)
            and not has_interactive_subworkflow_coordinator
            and not self.standby
            and not needs_operator_update
            and self.task.current_task is not None
            and not self.subworkflow_reparse_task
        )
        coordinator = (
            None
            if skip_subworkflow_coordinator
            else await self.start_coordinator_or_standby(
                self.coordinator_role_cls,
                workspace_id,
                saved_coordinator_name=self.checkpoint.coordinator_name,
            )
        )

        if not self.standby and not needs_operator_update:
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.apply_saved_task_quotas(self.task.current_task)
                self.was_activated = True
                self.active_event.set()
                self.request_workspace_reclamation()
            elif self.config.task is not None:
                self.was_activated = True
                self.active_event.set()
                self.request_workspace_reclamation()

        self.subflow_tasks.create_task(self.watch_stop_requests())
        self.subflow_tasks.create_task(self.watch_resume_requests())
        if self.has_owned_exploration_pool():
            self.subflow_tasks.create_task(self.publish_task_reports())
        if coordinator is not None and self.is_resident_coordinator_enabled():
            receive_task_worker = (
                self.subflow_tasks.create_task(coordinator.receive_task())
                if self.subworkflow_reparse_task
                else None
            )
            if not self.subworkflow_reparse_task:
                self.subflow_tasks.create_task(run_resident_coordinator_loop(self, coordinator))
        else:
            receive_task_worker = (
                self.subflow_tasks.create_task(coordinator.receive_task())
                if coordinator is not None
                else None
            )
        if not self.standby and needs_operator_update:
            self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

        await self.wait_until_active()
        if self.shutting_down or self.stop_requested.is_set():
            if not self.standby and (
                self.task.should_stop or self.operator_pause_reason is not None
            ):
                await self.after_lead_subflow()
                return WorkflowState.STOPPED
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        if self.subworkflow_reparse_task and receive_task_worker is not None:
            stop_waiter = asyncio.create_task(self.wait_for_terminal_stop())
            try:
                done, _ = await asyncio.wait(
                    {receive_task_worker, stop_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if receive_task_worker in done and not receive_task_worker.cancelled():
                    receive_error = receive_task_worker.exception()
                    if receive_error is not None:
                        raise receive_error
                    if not self.shutting_down and not self.stop_requested.is_set():
                        self.subworkflow_reparse_task = False
                        if coordinator is not None and self.is_resident_coordinator_enabled():
                            self.subflow_tasks.create_task(
                                run_resident_coordinator_loop(self, coordinator)
                            )
            finally:
                stop_waiter.cancel()
                with suppress(asyncio.CancelledError):
                    await stop_waiter
        if self.subworkflow_reparse_task:
            return WorkflowState.STOPPED

        revision = self.task.current_task
        if revision is None:
            revision = await self.task.wait_for_revision()
        if revision is None or self.shutting_down or self.stop_requested.is_set():
            if not self.standby and (
                self.task.should_stop or self.operator_pause_reason is not None
            ):
                await self.after_lead_subflow()
                return WorkflowState.STOPPED
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        self.was_activated = True
        self.can_clear_task_stop = False
        self.task.start_clock()
        for wg_name, role_cls in dict.fromkeys(
            (
                (self.lead_workgroup_name, self.lead_role_cls),
                (self.checker_workgroup_name, self.checker_role_cls),
            )
        ):
            await self.retire_over_quota_workgroup_seats(
                wg_name,
                role_cls,
                persist_checkpoint=False,
            )
        self.save_checkpoint()
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)
        if self.has_owned_exploration_pool():
            self.request_report_refresh()

        lead_task = asyncio.create_task(self.run_lead_subflow(workspace_id))
        stop_task = asyncio.create_task(self.wait_for_terminal_stop())
        primary_exc: BaseException | None = None
        try:
            done, _ = await asyncio.wait(
                {lead_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lead_task in done and not lead_task.cancelled():
                lead_error = lead_task.exception()
                if lead_error is not None:
                    raise lead_error
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            if (
                (primary_exc is None or isinstance(primary_exc, asyncio.CancelledError))
                and lead_task.done()
                and not lead_task.cancelled()
                and (lead_err := lead_task.exception()) is not None
            ):
                primary_exc = lead_err
            self._latch_lead_primary_exit(primary_exc)

            async def _finalize_lead_pool_state() -> None:
                if self.storage_abandoned:
                    return
                task_stop = self.task.recorded_stop
                if self._run_settlement.is_completed:
                    concluded_reason = (
                        task_stop.reason if task_stop is not None else self.session_concluded_reason
                    )
                    self.retire_active_candidates(concluded_reason)
                    self.workgroups.clear_pending_inboxes()
                    self.save_checkpoint()
                elif self._run_settlement.kind == "paused" and primary_exc is None:
                    if task_stop is not None and not task_stop.is_budget_limit:
                        self.retire_active_candidates(task_stop.reason)
                        self.workgroups.clear_pending_inboxes()
                    self.save_checkpoint()
                elif (
                    isinstance(primary_exc, asyncio.CancelledError)
                    and not self.standby
                    and not self._run_settlement.is_latched
                ):
                    self.report_outcome = (
                        task_stop.reason
                        if task_stop is not None
                        else (
                            self.operator_pause_reason
                            or self.report_outcome
                            or "Workflow paused before completion. Run `forersi resume` to continue."
                        )
                    )
                    if task_stop is not None and not task_stop.is_budget_limit:
                        self.retire_active_candidates(task_stop.reason)
                        self.workgroups.clear_pending_inboxes()
                    self.save_checkpoint()

            await run_teardown_sequence(
                lambda: drain_tasks_uncancelled((lead_task, stop_task), cancel=True),
                self.after_lead_subflow,
                _finalize_lead_pool_state,
            )

        return None if self._run_settlement.is_completed else WorkflowState.STOPPED

    async def close_workflow(self) -> None:
        """Persist checkpoint, freeze the active task clock, and wake waiting monitors on shutdown."""
        if self.was_activated and not self.standby and not self.storage_abandoned:
            self.exploration_pool.clear_open_active_work_spans()
            self.save_checkpoint()
        await super().close_workflow()
        self.closeout_verdict_event.set()
        self.operator_interrupt.set()

    # ------------------------------------------------------------------
    # Team member provisioning (cross-vendor family preference) & failover
    # ------------------------------------------------------------------

    @property
    def has_distinct_checker_role(self) -> bool:
        """Return `True` when `checker_role_cls` or `checker_workgroup_name` is distinct from `lead`."""
        return not (
            self.checker_role_cls is self.lead_role_cls
            and self.checker_workgroup_name == self.lead_workgroup_name
        )

    @property
    def saved_lead_agent_name(self) -> str | None:
        """Read the saved lead agent name (`supervisor_name` / `maintainer_name`) from `checkpoint`."""
        saved_name = getattr(self.checkpoint, self.lead_checkpoint_field, None)
        return str(saved_name) if isinstance(saved_name, str) and saved_name else None

    def set_saved_lead_agent_name(self, agent_name: str) -> None:
        """Record `agent_name` onto `checkpoint.<lead_checkpoint_field>`."""
        setattr(self.checkpoint, self.lead_checkpoint_field, agent_name)

    def preferred_peer_family(self, peer_group_name: str, peer_cls: type[BaseAgent]) -> str | None:
        """Return the model family of `peer_cls` so `Lead` and `Checker` diversify across vendors."""
        if (
            peer_cls is self.lead_role_cls
            and peer_cls is self.checker_role_cls
            and peer_group_name == self.lead_workgroup_name == self.checker_workgroup_name
        ):
            return None
        peer_group = self.workgroups.workgroups_by_name.get(peer_group_name)
        if peer_group is not None:
            members = peer_group.members_of_role(peer_cls)
            if members:
                runtime_config = members[0].agent_runtime.agent_config
                return infer_model_family(
                    canonical_harness_name(runtime_config.harness),
                    runtime_config.model,
                )
        revision = self.task.current_task
        if revision is not None:
            effective = self.effective_team_roles(revision.task_submission.agent_team.roles)
            active_allocations = [
                allocation
                for allocation in effective.get(peer_cls.role_name, ())
                if allocation.quota != 0
            ]
            if active_allocations:
                peer_harness = active_allocations[0].harness or self.config.harness_or_default
                return infer_model_family(
                    canonical_harness_name(peer_harness),
                    active_allocations[0].model,
                )
        return None

    async def ensure_role_member[RoleMemberT: BaseAgent](
        self,
        workspace_id: str,
        *,
        workgroup_name: str,
        role_cls: type[RoleMemberT],
        peer_workgroup_name: str,
        peer_cls: type[BaseAgent],
        saved_name: str | None,
    ) -> RoleMemberT:
        """Ensure one live quota-eligible `role_cls` member in `workgroup_name` (preferring cross-family)."""
        group = self.workgroups.ensure(workgroup_name)
        prior_names = [m.agent_name for m in group.members_of_role(role_cls)]
        await group.reactivate_members(self)
        for existing_member in sorted(
            list(group.members_of_role(role_cls)),
            key=self._over_quota_retirement_order,
        ):
            if existing_member.agent_runtime.closed or existing_member.state.is_terminal:
                await group.discard_member(existing_member)
                continue
            await self.retire_member_if_over_quota(existing_member)
        if (
            group.agents
            and not self.agent_scheduler.can_reuse_workgroup(group)
            and self.agent_scheduler.has_healthy_role_quota(role_cls)
        ):
            await group.close_members()
        peer_family = self.preferred_peer_family(peer_workgroup_name, peer_cls)
        existing = [
            m
            for m in group.members_of_role(role_cls)
            if not m.agent_runtime.closed and not m.state.is_terminal
        ]
        if (
            existing
            and role_cls.role_name == "Checker"
            and peer_family is not None
            and existing[0].state != AgentState.RUNNING
            and infer_model_family(
                canonical_harness_name(existing[0].agent_runtime.agent_config.harness),
                existing[0].agent_runtime.agent_config.model,
            )
            == peer_family
            and self.agent_scheduler.has_healthy_cross_family_slot(role_cls, peer_family)
        ):
            await group.close_members()
            existing = []
        if existing:
            return existing[0]
        retired_short = {
            full_key.partition("/")[2] or full_key for full_key in group.retired_records
        }
        group_saved = group.saved_agent_names.get(role_cls.role_name)
        effective_saved_name = saved_name
        if (
            group_saved
            and group_saved not in group.agents
            and group_saved not in retired_short
            and (
                effective_saved_name is None
                or effective_saved_name in prior_names
                or effective_saved_name in retired_short
            )
        ):
            effective_saved_name = group_saved
        elif (prior_names or (effective_saved_name and effective_saved_name in retired_short)) and (
            effective_saved_name is None
            or effective_saved_name in prior_names
            or effective_saved_name in retired_short
        ):
            seed_name = effective_saved_name or prior_names[-1]
            effective_saved_name = group.allocate_successor_member_name(seed_name)
            group.saved_agent_names[role_cls.role_name] = effective_saved_name
        pref_entry = self._preferred_role_settings.get(role_cls.role_name)
        pref_settings: ModelSettings | None = pref_entry[0] if pref_entry is not None else None
        pref_profile: AllocationProfileTuple | None = (
            pref_entry[1] if pref_entry is not None else None
        )
        if (pref_settings is None or pref_profile is None) and effective_saved_name:
            saved_cfg = self.resolve_saved_member_agent_config(
                role_cls.role_name,
                effective_saved_name,
            )
            if saved_cfg is not None:
                if pref_settings is None:
                    pref_settings = (
                        canonical_harness_name(saved_cfg.harness),
                        saved_cfg.model,
                        saved_cfg.effort,
                    )
                if pref_profile is None and (
                    saved_cfg.specialty or saved_cfg.skills or saved_cfg.knowledge
                ):
                    pref_profile = (
                        saved_cfg.specialty,
                        saved_cfg.skills,
                        saved_cfg.knowledge,
                    )
        while True:
            try:
                return await self.agent_scheduler.create_agent(
                    agent_class=role_cls,
                    workgroup=group,
                    workflow=self,
                    workspace_id=workspace_id,
                    is_entry_agent=False,
                    saved_agent_name=effective_saved_name,
                    preferred_settings=pref_settings,
                    preferred_profile=pref_profile,
                    preferred_exclude_family=peer_family,
                )
            except AgentQuotaExhaustedError as quota_error:
                if await self.failover_exhausted_agent(
                    quota_error,
                    required_roles=(role_cls,),
                ):
                    effective_saved_name = group.saved_agent_names.get(
                        role_cls.role_name,
                        effective_saved_name,
                    )
                    continue
                raise

    async def ensure_lead_member(self, workspace_id: str) -> LeadT:
        """Ensure one live quota-eligible `lead_role_cls` member in `lead_workgroup_name`."""
        lead = await self.ensure_role_member(
            workspace_id,
            workgroup_name=self.lead_workgroup_name,
            role_cls=self.lead_role_cls,
            peer_workgroup_name=self.checker_workgroup_name,
            peer_cls=self.checker_role_cls,
            saved_name=self.saved_lead_agent_name,
        )
        self.set_saved_lead_agent_name(lead.agent_name)
        if lead.needs_boundary_seat_account_switch():
            await lead.apply_pending_seat_account_switch()
        return cast("LeadT", lead)

    async def ensure_checker_member(self, workspace_id: str) -> CheckerT:
        """Ensure one live quota-eligible `checker_role_cls` member in `checker_workgroup_name`."""
        checker = await self.ensure_role_member(
            workspace_id,
            workgroup_name=self.checker_workgroup_name,
            role_cls=self.checker_role_cls,
            peer_workgroup_name=self.lead_workgroup_name,
            peer_cls=self.lead_role_cls,
            saved_name=self.checkpoint.checker_name,
        )
        self.checkpoint.checker_name = checker.agent_name
        return cast("CheckerT", checker)

    def is_member_in_blind_check(self, target_member: str) -> bool:
        """Return `True` when the lead member is awaiting an in-flight blind `Checker` verdict."""
        if getattr(self.checkpoint, "blind_check_candidate_id", None):
            return True
        if getattr(self.checkpoint, "current_stage", None) == "blind_check":
            return True
        _, member, _ = self._resolve_lead_watchdog_kick_target(target_member)
        return bool(member is not None and getattr(member, "awaiting_blind_check", False))

    def build_quota_failover_briefing(
        self,
        exhausted_agent: BaseAgent,
        *,
        reason: str,
    ) -> Turn1Briefing:
        """Build a 4D `kind='boundary'` Turn-1 handoff briefing before quota failover onto `-2/-3`."""
        base = build_default_boundary_briefing(exhausted_agent, kind="boundary")
        prior_full = exhausted_agent.get_full_name()
        ckpt_path = str((self.workflow_runtime_directory / CHECKPOINT_FILENAME).resolve())
        verified_facts: list[VerifiedFact] = [
            VerifiedFact(
                source=ckpt_path,
                fact=(
                    f"`{prior_full}` hit model quota ({reason}); durable checkpoint, working "
                    "register, and on-disk workspace state remain authoritative."
                ),
            ),
            *(
                VerifiedFact(source=ckpt_path, fact=line)
                for line in exhausted_agent.handoff_state_lines()[:6]
                if line.strip()
            ),
            *base.verified_code_and_env_facts,
        ]
        return base.model_copy(
            update={
                "verified_code_and_env_facts": tuple(verified_facts[:16]),
            }
        )

    def _over_quota_retirement_order(self, member: BaseAgent) -> tuple[int, int]:
        """Sort zero-limit/depleted slots first and highest logical seat numbers first."""
        slot = self.agent_scheduler.active_agents.get(member)
        zero_or_exhausted = 0
        if slot is not None:
            role_cls, settings = slot
            limit = self.agent_scheduler.quotas.get(role_cls, {}).get(settings, 0)
            if limit == 0 or self.agent_scheduler.is_pair_exhausted(settings[0], settings[1]):
                zero_or_exhausted = -1
        _, seat_num, _ = parse_member_seat_and_generation(member.agent_name)
        return (zero_or_exhausted, -seat_num)

    async def retire_member_if_over_quota(
        self,
        member: BaseAgent,
        *,
        persist_checkpoint: bool = True,
    ) -> bool:
        """Retire an idle over-quota lead or checker member, preserving 4D handoff onto `-2/-3` when lead quota remains."""
        if not member.can_retire_if_over_quota():
            return False
        prior_name = member.agent_name
        prior_full = member.get_full_name()
        role_cls = type(member)
        workgroup = member.workgroup
        max_cap = self.agent_scheduler.max_concurrent_role(role_cls)
        live_count = sum(
            1
            for peer in workgroup.members_of_role(role_cls)
            if not peer.agent_runtime.closed and not peer.state.is_terminal
        )
        needs_replacement_seat = max_cap == "unlimited" or (
            int(max_cap) > 0 and (live_count - 1) < int(max_cap)
        )
        if (
            member.role_name != "Checker"
            and needs_replacement_seat
            and self.agent_scheduler.has_healthy_role_quota(role_cls)
        ):
            successor_name = await retire_agent_onto_successor_seat(
                member,
                reason=f"Live backend/model switch from {prior_full}",
                planned=False,
            )
            if self.saved_lead_agent_name == prior_name:
                self.set_saved_lead_agent_name(successor_name)
            workgroup.saved_agent_names[member.role_name] = successor_name
            if successor_name not in workgroup.saved_member_names:
                workgroup.saved_member_names.append(successor_name)
            if persist_checkpoint:
                self.save_checkpoint()
            return True
        retired = await member.retire_if_over_quota()
        if retired:
            if workgroup.saved_agent_names.get(member.role_name) == prior_name:
                workgroup.saved_agent_names.pop(member.role_name, None)
            if (
                member.role_name == "Checker"
                and needs_replacement_seat
                and self.agent_scheduler.has_healthy_role_quota(role_cls)
            ):
                successor_name = workgroup.allocate_successor_member_name(prior_name)
                if successor_name not in workgroup.saved_member_names:
                    workgroup.saved_member_names.append(successor_name)
                if self.checkpoint.checker_name == prior_name:
                    self.checkpoint.checker_name = successor_name
            if persist_checkpoint:
                self.save_checkpoint()
        return retired

    async def retire_over_quota_workgroup_seats(
        self,
        workgroup_name: str,
        role_cls: type[BaseAgent],
        *,
        exclude_members: Collection[BaseAgent] = (),
        sync_extra_tools: bool = False,
        persist_checkpoint: bool = True,
    ) -> bool:
        """Retire idle over-quota `role_cls` members and trim/archive excess unspawned `saved_member_names`."""
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        if group is None:
            return False
        excluded = set(exclude_members)
        idle_members = [
            member
            for member in list(group.members_of_role(role_cls))
            if member not in excluded
            and not member.is_starting
            and not member.agent_runtime.closed
            and not member.state.is_terminal
            and member.state != AgentState.RUNNING
        ]
        mutated = False
        for member in sorted(idle_members, key=self._over_quota_retirement_order):
            if sync_extra_tools:
                member.sync_extra_role_tools(self.extra_role_tools(member))
            if await self.retire_member_if_over_quota(member, persist_checkpoint=False):
                mutated = True

        role_prefix = role_cls.role_name.lower()
        cap = self._configured_role_quota_cap(role_cls)
        if cap is not None:
            cap_int = max(0, int(cap))
            live_names = {
                member.agent_name
                for member in group.members_of_role(role_cls)
                if not member.agent_runtime.closed and not member.state.is_terminal
            }
            unspawned_candidates: list[str] = [
                name
                for name in list(group.saved_member_names)
                if name not in live_names
                and not group.is_member_retired(name)
                and parse_member_seat_and_generation(name)[0] == role_prefix
            ]
            role_saved = group.saved_agent_names.get(role_cls.role_name)
            if (
                role_saved
                and role_saved not in live_names
                and role_saved not in unspawned_candidates
                and not group.is_member_retired(role_saved)
                and parse_member_seat_and_generation(role_saved)[0] == role_prefix
            ):
                unspawned_candidates.append(role_saved)
            unspawned = sorted(
                unspawned_candidates,
                key=lambda name: parse_member_seat_and_generation(name)[1],
                reverse=True,
            )
            excess = max(0, len(live_names) + len(unspawned) - cap_int)
            for trimmed_name in unspawned[:excess]:
                if group.saved_agent_names.get(role_cls.role_name) == trimmed_name:
                    group.saved_agent_names.pop(role_cls.role_name, None)
                await asyncio.to_thread(
                    archive_unspawned_member_retirement,
                    self,
                    group,
                    trimmed_name,
                )
                if (
                    self.checkpoint.workgroup_members
                    and group.workgroup_name in self.checkpoint.workgroup_members
                ):
                    self.checkpoint.workgroup_members[group.workgroup_name] = [
                        m
                        for m in self.checkpoint.workgroup_members[group.workgroup_name]
                        if m != trimmed_name
                    ]
                mutated = True

        if mutated:
            remaining = [
                name
                for name in group.active_member_names(
                    dormant_agents=frozenset(self.agent_scheduler.dormant_agents)
                )
                if parse_member_seat_and_generation(name)[0] == role_prefix
            ]
            next_primary = remaining[0] if remaining else None
            if next_primary is not None:
                group.saved_agent_names[role_cls.role_name] = next_primary
            else:
                group.saved_agent_names.pop(role_cls.role_name, None)
            if workgroup_name == self.lead_workgroup_name and role_cls is self.lead_role_cls:
                setattr(self.checkpoint, self.lead_checkpoint_field, next_primary)
            if workgroup_name == self.checker_workgroup_name and role_cls is self.checker_role_cls:
                self.checkpoint.checker_name = next_primary
            if persist_checkpoint:
                self.save_checkpoint()
            else:
                self.snapshot_checkpoint_for_save()
        return mutated

    async def failover_exhausted_agent(
        self,
        error: AgentQuotaExhaustedError,
        *,
        required_roles: tuple[type[BaseAgent], ...],
        fallback_agent: BaseAgent | None = None,
        sync_target_scheduler: Any | None = None,
    ) -> bool:
        """Mark the exhausted agent's model depleted; replace onto `-2/-3` with 4D heritage when backup quota exists."""
        exhausted_agent = error.agent or fallback_agent
        prior_name = exhausted_agent.agent_name if exhausted_agent is not None else ""
        prior_full = exhausted_agent.get_full_name() if exhausted_agent is not None else ""
        successor_name = ""
        failover_briefing: Turn1Briefing | None = None
        had_saved_history = False

        async def assign_successor_before_replace() -> None:
            nonlocal successor_name, failover_briefing, had_saved_history
            if exhausted_agent is None:
                return
            workgroup = exhausted_agent.workgroup
            had_saved_history, successor_name = await prepare_quota_failover_successor(
                self,
                exhausted_agent,
            )
            if not had_saved_history:
                if (
                    prior_name
                    and prior_name not in workgroup.saved_member_names
                    and self.saved_lead_agent_name != prior_name
                    and self.checkpoint.checker_name != prior_name
                ):
                    workgroup.saved_member_names.append(prior_name)
                return
            if exhausted_agent.role_name != "Checker":
                failover_briefing = await asyncio.to_thread(
                    self.build_quota_failover_briefing,
                    exhausted_agent,
                    reason=str(error),
                )
            if self.saved_lead_agent_name == prior_name:
                setattr(self.checkpoint, self.lead_checkpoint_field, successor_name)
                workgroup.saved_agent_names[exhausted_agent.role_name] = successor_name
            if self.checkpoint.checker_name in (None, prior_name) and (
                exhausted_agent.role_name == self.checker_role_cls.role_name
            ):
                self.checkpoint.checker_name = successor_name
                workgroup.saved_agent_names[exhausted_agent.role_name] = successor_name
            if successor_name not in workgroup.saved_member_names:
                workgroup.saved_member_names.append(successor_name)

        live_to_discard = (
            exhausted_agent
            if (
                exhausted_agent is not None
                and exhausted_agent.agent_name in exhausted_agent.workgroup.agents
            )
            else None
        )
        replaced = await self.resolve_quota_exhaustion(
            live_to_discard,
            error,
            required_roles=required_roles,
            sync_target_scheduler=sync_target_scheduler,
            before_replace=assign_successor_before_replace,
        )
        if replaced:
            if (
                exhausted_agent is not None
                and exhausted_agent.role_name != "Checker"
                and had_saved_history
            ):
                await finalize_quota_failover_handoff(
                    self,
                    exhausted_agent,
                    prior_short=prior_name,
                    prior_full=prior_full,
                    successor_short=successor_name,
                    error=error,
                    briefing=failover_briefing,
                )
            logger.warning("Failing over after model quota exhaustion: {}", error)
        return replaced

    async def run_resilient_checker_turn[VerdictT](
        self,
        workspace_id: str,
        invoke: Callable[[CheckerT], Awaitable[VerdictT]],
        *,
        explicit_checker: CheckerT | None = None,
        acquire_checker: Callable[[], Awaitable[CheckerT]] | None = None,
        release_checker: Callable[[CheckerT], Awaitable[object]] | None = None,
        retire_faulted_checker: Callable[[CheckerT, str], Awaitable[None]] | None = None,
        on_acquired: Callable[[CheckerT], None] | None = None,
        on_attempt_end: Callable[[], None] | None = None,
        after_quota_failover: Callable[[], Awaitable[None]] | None = None,
        sync_target_scheduler: Any | None = None,
        is_stopping: Callable[[], bool] | None = None,
        retry_delay_seconds: float = 30.0,
    ) -> tuple[CheckerT, VerdictT]:
        """Execute `invoke(checker)` with transient backoff, up to 2 fresh blank-slate respawns, and quota failover."""
        transient_failures = 0
        local_respawns = 0
        timeout_respawns = 0
        lead_label = self.lead_role_cls.role_name

        def _workflow_stopping() -> bool:
            return (
                bool(is_stopping and is_stopping())
                or self.shutting_down
                or self.stop_requested.is_set()
                or self.task.should_stop
                or self.is_operator_host_stopping()
            )

        async def _retire_checker(target: CheckerT, reason: str) -> None:
            if retire_faulted_checker is not None:
                await retire_faulted_checker(target, reason)
            else:
                await self._retire_faulted_checker_member(target, reason=reason)

        while True:
            active_checker: CheckerT | None = None
            try:
                active_checker = (
                    explicit_checker
                    if explicit_checker is not None
                    else (
                        await acquire_checker()
                        if acquire_checker is not None
                        else await self.ensure_checker_member(workspace_id)
                    )
                )
                if on_acquired is not None:
                    on_acquired(active_checker)
                verdict = await invoke(active_checker)
                return active_checker, verdict
            except AgentTransientTurnError as transient_error:
                if (is_stopping is not None and is_stopping()) or self.is_operator_host_stopping():
                    raise asyncio.CancelledError(
                        "Checker turn interrupted because session is stopping."
                    ) from None
                is_timeout = is_wall_clock_turn_timeout(transient_error)
                self.save_checkpoint()
                if is_timeout:
                    # A wall-clock turn timeout already consumed a full Checker window; never
                    # multiply by `max_attempts` in place—respawn at most one clean window.
                    if explicit_checker is None and active_checker is not None:
                        await _retire_checker(
                            active_checker,
                            f"Checker wall-clock turn timeout on {active_checker.get_full_name()}: {transient_error}",
                        )
                    if explicit_checker is None and timeout_respawns < 1 and not _workflow_stopping():
                        timeout_respawns += 1
                        logger.warning(
                            "Checker turn hit wall-clock timeout ({}); retrying once (1/1) in a fresh blank-slate Checker window.",
                            transient_error,
                        )
                        continue
                    raise
                transient_failures += 1
                if (
                    explicit_checker is None
                    and active_checker is not None
                    and (active_checker.agent_runtime.closed or active_checker.state.is_terminal)
                ):
                    await _retire_checker(
                        active_checker,
                        f"Closed/terminal Checker runtime on {active_checker.get_full_name()}: {transient_error}",
                    )
                if transient_failures >= self.config.max_attempts:
                    verified = (
                        active_checker.ensure_model_verified_from_history()
                        if active_checker is not None
                        else True
                    )
                    if (
                        explicit_checker is None
                        and local_respawns < 1
                        and not _workflow_stopping()
                        and is_conversation_local_turn_fault(
                            transient_error,
                            model_verified=verified,
                            include_exhausted_transient=True,
                        )
                    ):
                        local_respawns += 1
                        transient_failures = 0
                        if active_checker is not None:
                            await _retire_checker(
                                active_checker,
                                f"Transient fault exhausted on {active_checker.get_full_name()}: {transient_error}",
                            )
                        continue
                    raise
                logger.warning(
                    "Checker audit interrupted by transient error (recovery {}/{}); retrying in {:.0f}s without rerunning {}: {}",
                    transient_failures,
                    self.config.max_attempts,
                    retry_delay_seconds,
                    lead_label,
                    transient_error,
                )
                await asyncio.sleep(retry_delay_seconds)
            except AgentQuotaExhaustedError as quota_error:
                if explicit_checker is not None or not await self.failover_exhausted_agent(
                    quota_error,
                    required_roles=(self.checker_role_cls,),
                    fallback_agent=active_checker,
                    sync_target_scheduler=sync_target_scheduler,
                ):
                    raise
                if after_quota_failover is not None:
                    await after_quota_failover()
            except (AgentTurnError, RuntimeError) as turn_error:
                if isinstance(turn_error, RuntimeError) and (
                    (is_stopping is not None and is_stopping()) or self.is_operator_host_stopping()
                ):
                    raise asyncio.CancelledError(
                        "Checker turn interrupted because session is stopping."
                    ) from None
                stopping = _workflow_stopping()
                if (
                    isinstance(turn_error, RuntimeError)
                    and explicit_checker is None
                    and is_closed_runtime_turn_race(
                        turn_error, active_checker, workflow_stopping=stopping
                    )
                ):
                    if (
                        active_checker is not None
                        and active_checker.agent_name in active_checker.workgroup.agents
                    ):
                        await active_checker.workgroup.discard_member(active_checker)
                    continue
                verified = (
                    active_checker.ensure_model_verified_from_history()
                    if active_checker is not None
                    else True
                )
                if (
                    explicit_checker is None
                    and not stopping
                    and is_conversation_local_turn_fault(turn_error, model_verified=verified)
                ):
                    if active_checker is not None:
                        await _retire_checker(
                            active_checker,
                            f"Conversation-local Checker fault: {turn_error}",
                        )
                    if local_respawns < 2:
                        local_respawns += 1
                        logger.warning(
                            "Checker {} hit conversation-local turn fault ({}); archived usage and retrying ({}/2) in a fresh blank-slate Checker session.",
                            active_checker.get_full_name()
                            if active_checker is not None
                            else "sidecar-checker",
                            turn_error,
                            local_respawns,
                        )
                        continue
                raise
            finally:
                if on_attempt_end is not None:
                    on_attempt_end()
                if (
                    explicit_checker is None
                    and release_checker is not None
                    and active_checker is not None
                ):
                    await release_checker(active_checker)

    async def _retire_faulted_checker_member(
        self,
        checker: BaseAgent,
        *,
        reason: str,
    ) -> None:
        """Archive `checker` transcript and token spend onto `retired_records` and advance `checker_name`."""
        _ = AgentStepSubmissionError
        prior_name = checker.agent_name
        workgroup = checker.workgroup
        if prior_name in workgroup.agents and not checker.state.is_terminal:
            successor_name = await retire_agent_onto_successor_seat(
                checker,
                reason=reason,
                planned=False,
            )
        else:
            if prior_name in workgroup.agents:
                workgroup.consume_saved_member_name(prior_name)
                await workgroup.discard_member(checker, forget_saved_name=True)
            else:
                await asyncio.to_thread(
                    archive_unspawned_member_retirement,
                    self,
                    workgroup,
                    prior_name,
                    explicit_files=checker.agent_runtime.conversation_files() or None,
                )
            discovered = await asyncio.to_thread(discover_saved_members, self.session_directory)
            historical_wg_names = tuple(
                ag_name for wg_name, ag_name in discovered if wg_name == workgroup.workgroup_name
            )
            successor_name = workgroup.allocate_successor_member_name(
                prior_name,
                historical_names=historical_wg_names,
            )
        if successor_name not in workgroup.saved_member_names:
            workgroup.saved_member_names.append(successor_name)
        if self.checkpoint.checker_name in (None, prior_name):
            self.checkpoint.checker_name = successor_name
        if workgroup.saved_agent_names.get(self.checker_role_cls.role_name) in (None, prior_name):
            workgroup.saved_agent_names[self.checker_role_cls.role_name] = successor_name
        self.save_checkpoint()
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)

    # ------------------------------------------------------------------
    # Standby, operator steering, stop handling, and checkpoint helpers
    # ------------------------------------------------------------------

    def lead_saved_idle_state(self) -> str:
        """Return the running idle state (`'waiting'` or `'sleeping'`) for an uninstantiated lead member."""
        return "sleeping"

    def _configured_role_quota_cap(self, role_cls: type[BaseAgent]) -> int | None:
        """Return configured concurrent seat cap (`None` for unlimited, `0` when disabled) for `role_cls`."""
        if self.task.current_task is not None:
            raw_role = self.task.current_task.task_submission.agent_team.roles.get(
                role_cls.role_name
            )
            if raw_role and not any(alloc.quota != 0 for alloc in raw_role):
                return 0
            effective = self.effective_revision_team_roles(self.task.current_task)
            active_allocs = [
                alloc for alloc in effective.get(role_cls.role_name, ()) if alloc.quota != 0
            ]
            if not active_allocs:
                return 0
            if any(alloc.quota == "unlimited" for alloc in active_allocs):
                return None
            return sum(int(alloc.quota) for alloc in active_allocs)
        max_cap = self.agent_scheduler.max_concurrent_role(role_cls)
        return None if max_cap == "unlimited" else max(0, int(max_cap))

    def _has_active_role_quota(self, role_cls: type[BaseAgent]) -> bool:
        """Return `True` when `role_cls` currently holds at least one non-zero quota allocation."""
        if self.task.current_task is None:
            return False
        cap = self._configured_role_quota_cap(role_cls)
        return cap is None or cap > 0

    def _is_retired_member_name(self, workgroup_name: str, agent_name: str) -> bool:
        """Return `True` when `(workgroup_name, agent_name)` is recorded in `retired_records`."""
        full_key = f"{workgroup_name}/{agent_name}"
        if full_key in self.checkpoint.retired_records:
            return True
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        return group is not None and group.is_member_retired(agent_name)

    def _has_saved_member_history(self, workgroup_name: str, agent_name: str) -> bool:
        """Return `True` when `(workgroup_name, agent_name)` owns saved transcripts on disk."""
        return bool(
            find_saved_member_harnesses(self.session_directory, workgroup_name, agent_name)
            or list_saved_member_transcript_files(
                self.session_directory,
                workgroup_name,
                agent_name,
            )
        )

    def _saved_role_member_names(
        self,
        workgroup_name: str,
        role_cls: type[BaseAgent],
    ) -> tuple[str, ...]:
        """Return ordered non-retired live and saved member names for `(workgroup_name, role_cls)`."""
        role_prefix = role_cls.role_name.lower()
        dormant = frozenset(self.agent_scheduler.dormant_agents)
        collected: list[str] = []
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        if group is not None:
            for member in group.members_of_role(role_cls):
                if (not member.state.is_terminal or member in dormant) and not (
                    self._is_retired_member_name(workgroup_name, member.agent_name)
                ):
                    collected.append(member.agent_name)
            for candidate in group.saved_member_names:
                if parse_member_seat_and_generation(candidate)[0] == role_prefix and not (
                    self._is_retired_member_name(workgroup_name, candidate)
                ):
                    collected.append(candidate)
            role_saved = group.saved_agent_names.get(role_cls.role_name)
            if role_saved and not self._is_retired_member_name(workgroup_name, role_saved):
                collected.append(role_saved)

        if self.checkpoint.workgroup_members:
            for candidate in self.checkpoint.workgroup_members.get(workgroup_name, ()):
                clean_cand = str(candidate).strip()
                if (
                    clean_cand
                    and parse_member_seat_and_generation(clean_cand)[0] == role_prefix
                    and not self._is_retired_member_name(workgroup_name, clean_cand)
                ):
                    collected.append(clean_cand)

        if (
            workgroup_name == self.lead_workgroup_name
            and role_cls is self.lead_role_cls
            and (saved_lead := self.saved_lead_agent_name)
            and not self._is_retired_member_name(workgroup_name, saved_lead)
        ):
            collected.append(saved_lead)
        if (
            workgroup_name == self.checker_workgroup_name
            and role_cls is self.checker_role_cls
            and (saved_ck := self.checkpoint.checker_name)
            and not self._is_retired_member_name(workgroup_name, saved_ck)
        ):
            collected.append(saved_ck)

        ordered = sorted(
            dict.fromkeys(collected),
            key=lambda name: (
                parse_member_seat_and_generation(name)[1],
                parse_member_seat_and_generation(name)[2],
                parse_member_seat_and_generation(name)[0],
            ),
        )
        return tuple(ordered)

    def _default_unspawned_lead_name(self) -> str | None:
        """Return the reserved lead member name before Turn-1 instantiation when lead quota is active."""
        if not self._has_active_role_quota(self.lead_role_cls):
            return None
        saved_leads = self._saved_role_member_names(self.lead_workgroup_name, self.lead_role_cls)
        if saved_leads:
            return saved_leads[0]
        lead_group = self.workgroups.ensure(self.lead_workgroup_name)
        if lead_group.agents:
            return None
        return self.resolve_workgroup_seat_name(
            self.lead_workgroup_name,
            self.lead_role_cls.role_name.lower(),
            1,
            rebase_paths=True,
        )

    def _effective_active_role_member_names(
        self,
        workgroup_name: str,
        role_cls: type[BaseAgent],
        *,
        allow_attached_default: bool = False,
    ) -> tuple[str, ...]:
        """Return active saved/live member names within current role quota for `(workgroup_name, role_cls)`."""
        if not self._has_active_role_quota(role_cls):
            return ()
        saved = self._saved_role_member_names(workgroup_name, role_cls)
        if saved:
            cap = self._configured_role_quota_cap(role_cls)
            return saved[:cap] if (cap is not None and cap >= 0) else saved
        if (
            allow_attached_default
            and (
                self.enclosing_parent_workflow is not None
                or (self.task.current_task is not None and not self.standby)
            )
            and (default_lead := self._default_unspawned_lead_name())
        ):
            return (default_lead,)
        return ()

    def saved_live_member_states(self) -> dict[tuple[str, str], str]:
        """Return `(workgroup_name, agent_name) -> state` for all active uninstantiated members."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return {}
        states: dict[tuple[str, str], str] = {}
        if self.checkpoint.coordinator_name:
            states[self.config.GLOBAL_WORKGROUP_NAME, self.checkpoint.coordinator_name] = "ready"
        lead_idle = self.lead_saved_idle_state()
        for lead_name in self._effective_active_role_member_names(
            self.lead_workgroup_name,
            self.lead_role_cls,
            allow_attached_default=True,
        ):
            states[self.lead_workgroup_name, lead_name] = lead_idle
        if (self.checker_workgroup_name, self.checker_role_cls) != (
            self.lead_workgroup_name,
            self.lead_role_cls,
        ):
            for checker_name in self._effective_active_role_member_names(
                self.checker_workgroup_name,
                self.checker_role_cls,
            ):
                states.setdefault((self.checker_workgroup_name, checker_name), "sleeping")
        return states

    def saved_workgroup_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved or reserved lead/checker member names awaiting lazy instantiation."""
        names = list(super().saved_workgroup_member_names(workgroup_name))
        if workgroup_name == self.lead_workgroup_name:
            names.extend(
                self._effective_active_role_member_names(
                    self.lead_workgroup_name,
                    self.lead_role_cls,
                    allow_attached_default=True,
                )
            )
            if not names and (lead_name := self._default_unspawned_lead_name()):
                names.append(lead_name)
        if workgroup_name == self.checker_workgroup_name and (
            self.checker_workgroup_name,
            self.checker_role_cls,
        ) != (self.lead_workgroup_name, self.lead_role_cls):
            names.extend(
                self._effective_active_role_member_names(
                    self.checker_workgroup_name,
                    self.checker_role_cls,
                )
            )
        return tuple(dict.fromkeys(name for name in names if name))

    def logical_workgroup_names(self) -> tuple[str, ...]:
        """Include `lead_workgroup_name` and `checker_workgroup_name` even before Turn-1 spawn."""
        return tuple(
            dict.fromkeys(
                (
                    *super().logical_workgroup_names(),
                    self.lead_workgroup_name,
                    self.checker_workgroup_name,
                )
            )
        )

    def uninstantiated_member_state_entries(
        self,
        *,
        paused_all: bool = False,
    ) -> Sequence[dict[str, object]]:
        """Return `agent_states.json` member entries for saved lead/checker members not yet spawned."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return ()
        entries: list[dict[str, object]] = []
        seen_pairs: set[tuple[str, str]] = set()
        obs_cid = getattr(self.checkpoint, "observing_candidate_id", None)
        lead_item_ids = (str(obs_cid),) if isinstance(obs_cid, str) and obs_cid else ()
        role_specs: list[tuple[str, type[BaseAgent], str, tuple[str, ...], bool]] = [
            (
                self.lead_workgroup_name,
                self.lead_role_cls,
                self.lead_saved_idle_state(),
                lead_item_ids,
                True,
            ),
        ]
        if (self.checker_workgroup_name, self.checker_role_cls) != (
            self.lead_workgroup_name,
            self.lead_role_cls,
        ):
            role_specs.append(
                (self.checker_workgroup_name, self.checker_role_cls, "sleeping", (), False)
            )

        for wg_name, role_cls, idle_state, item_ids, allow_default in role_specs:
            group = self.workgroups.workgroups_by_name.get(wg_name)
            active_names = self._effective_active_role_member_names(
                wg_name,
                role_cls,
                allow_attached_default=allow_default,
            )
            active_set = set(active_names)
            for member_name in active_names:
                if (wg_name, member_name) in seen_pairs:
                    continue
                if group is not None and member_name in group.agents:
                    continue
                seen_pairs.add((wg_name, member_name))
                entries.append(
                    build_saved_member_state_entry(
                        self,
                        workgroup=wg_name,
                        agent_name=member_name,
                        role_name=role_cls.role_name,
                        state=idle_state,
                        item_ids=item_ids,
                        paused_all=paused_all,
                    )
                )
            for saved_member in self._saved_role_member_names(wg_name, role_cls):
                if saved_member in active_set or (wg_name, saved_member) in seen_pairs:
                    continue
                if group is not None and saved_member in group.agents:
                    continue
                if not self._is_retired_member_name(
                    wg_name, saved_member
                ) and self._has_saved_member_history(wg_name, saved_member):
                    seen_pairs.add((wg_name, saved_member))
                    entries.append(
                        build_saved_member_state_entry(
                            self,
                            workgroup=wg_name,
                            agent_name=saved_member,
                            role_name=role_cls.role_name,
                            state="retired",
                            paused_all=paused_all,
                        )
                    )
        return entries

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        if self.prior_state == WorkflowState.COMPLETED:
            return set()
        paused: set[tuple[str, str]] = set()
        if self.checkpoint.coordinator_name:
            paused.add((self.config.GLOBAL_WORKGROUP_NAME, self.checkpoint.coordinator_name))
        for lead_name in self._effective_active_role_member_names(
            self.lead_workgroup_name, self.lead_role_cls
        ):
            paused.add((self.lead_workgroup_name, lead_name))
        for checker_name in self._effective_active_role_member_names(
            self.checker_workgroup_name, self.checker_role_cls
        ):
            paused.add((self.checker_workgroup_name, checker_name))
        return paused

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize `runtime/workflow/cycle_state_card.md` ahead of generic session files."""
        if agent.role_name == "Checker":
            return ()
        state_card = self.workflow_runtime_directory / "cycle_state_card.md"
        priority = [state_card] if state_card.is_file() else []
        for extra in super().compaction_reanchor_paths(agent):
            if extra not in priority:
                priority.append(extra)
        return tuple(priority)

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Include `cycle_state_card.md` active state and carryover open items for lead handoffs."""
        if agent.role_name == "Checker":
            return ()
        sections = list(super().handoff_sections(agent))
        state_card = self.workflow_runtime_directory / "cycle_state_card.md"
        if state_card.is_file():
            with suppress(OSError):
                card_lines = [
                    line.rstrip()
                    for line in state_card.read_text(encoding="utf-8").splitlines()
                    if line.strip() and line.strip() != "# Active Cycle State Card"
                ]
                if card_lines:
                    sections.append(
                        ("Previous Cycle State & Carryover Open Items", tuple(card_lines))
                    )
        return tuple(sections)

    async def rotate_lead_if_needed(
        self,
        agent: BaseAgent | None,
        *,
        next_reasons: Sequence[str] = (),
        allow_active_worktree_relay: bool = False,
        force_relay: bool = False,
        relay_reason: str = "",
        relay_briefing: Turn1Briefing | None = None,
    ) -> bool:
        """Rotate `agent` at a settled cycle boundary or active-worktree slice relay."""
        if (
            agent is None
            or self.shutting_down
            or bool(self.checkpoint.pending_feedback)
            or any(reason.startswith("checker_") for reason in next_reasons)
        ):
            return False
        if not allow_active_worktree_relay:
            if (
                self.checkpoint.pending_cycle_state
                or any(reason.startswith("continue_") for reason in next_reasons)
                or any(nid != BASELINE_ID for nid in agent.active_usage_node_ids() if nid)
            ):
                return False
            if self.has_owned_exploration_pool():
                with suppress(OSError, ValueError):
                    if any(
                        item.exploration_id
                        and item.exploration_id != BASELINE_ID
                        and item.status in ACTIVE_EXPLORATION_STATUSES
                        for item in self.exploration_pool.list()
                    ):
                        return False
        effective_reason = relay_reason
        if not force_relay:
            if not agent.agent_runtime.has_saved_conversation():
                await agent.apply_pending_seat_account_switch()
            detected_reason = check_boundary_rotation_due(agent)
            if detected_reason is None:
                return False
            effective_reason = effective_reason or detected_reason
        pending_acct_switch = agent.needs_boundary_seat_account_switch()

        prior_name = agent.agent_name
        role_name = agent.role_name
        cfg = agent.agent_runtime.agent_config
        prior_slot = self.agent_scheduler.active_agents.get(agent)
        prior_settings: ModelSettings = (
            prior_slot[1]
            if prior_slot is not None
            else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
        )
        self._preferred_role_settings[role_name] = (
            prior_settings,
            (agent.specialty, cfg.skills, cfg.knowledge),
        )
        workgroup = agent.workgroup
        successor_name = await retire_agent_onto_successor_seat(
            agent,
            reason=effective_reason or f"compactions={agent.observed_compaction_events}",
            briefing=relay_briefing,
        )
        if successor_name not in workgroup.saved_member_names:
            workgroup.saved_member_names.append(successor_name)
        if role_name == self.lead_role_cls.role_name and self.saved_lead_agent_name in (
            None,
            prior_name,
        ):
            self.set_saved_lead_agent_name(successor_name)
        if workgroup.saved_agent_names.get(role_name) in (None, prior_name):
            workgroup.saved_agent_names[role_name] = successor_name
        if pending_acct_switch:
            from forersi.agent_runtimes.account_profiles import bind_member_session_oauth_lease

            await asyncio.to_thread(
                bind_member_session_oauth_lease,
                cfg.harness,
                self.session_directory,
                workgroup.workgroup_name,
                successor_name,
                default_model=cfg.model,
                allow_idle_ignition=True,
            )
        self.save_checkpoint()
        self.publish_agent_states()
        return True

    async def activate_from_coordinator(
        self,
        *,
        preserve_pause_at_cost: bool = False,
    ) -> None:
        """Transition out of `standby` (when needed), restore quotas, and wake `wait_until_active`."""
        if self.task.current_task is not None:
            await self.apply_saved_task_quotas(self.task.current_task)
        await super().activate_from_coordinator(preserve_pause_at_cost=preserve_pause_at_cost)

    async def wait_for_terminal_stop(self) -> None:
        """Block until either `Task.wait_for_stop()` latches or an operator stop is requested."""
        await self.wait_for_first_signal(
            self.task.wait_for_stop(),
            self.stop_requested.wait(),
        )

    def _latch_lead_primary_exit(self, active_exception: BaseException | None = None) -> None:
        """Idempotently latch the `LeadCheckerPoolWorkflow` outcome before async sidecar teardown."""
        if active_exception is not None:
            self._run_settlement.latch_exception(self, active_exception)
            return
        task_stop = self.task.recorded_stop
        if (
            self.operator_pause_reason is not None
            or self.stop_requested.is_set()
            or (task_stop is not None and not task_stop.is_natural_completion)
        ):
            outcome_text = (
                task_stop.reason
                if task_stop is not None
                else (self.operator_pause_reason or self.report_outcome)
            )
            self._run_settlement.latch_outcome(
                self,
                completed=False,
                report_outcome=outcome_text,
            )
            return
        outcome_text = (
            (
                f"{task_stop.reason}\n\n{task_stop.evidence}"
                if task_stop.evidence
                else task_stop.reason
            )
            if task_stop is not None
            else self.report_outcome
        )
        self._run_settlement.latch_outcome(
            self,
            completed=True,
            report_outcome=outcome_text,
        )

    def is_concluding_as_completed(
        self,
        active_exception: BaseException | None = None,
    ) -> bool:
        """Return whether `LeadCheckerPoolWorkflow.run_workflow` is concluding naturally (`None`)."""
        if self._run_settlement.is_latched:
            return self._run_settlement.is_completed
        if (
            self.pausing_on_shutdown
            or active_exception is not None
            or self.operator_pause_reason is not None
            or bool(self.stop_reason)
            or self.stop_requested.is_set()
            or self.is_operator_host_stopping()
        ):
            return False
        task_stop = self.task.recorded_stop
        return task_stop is None or task_stop.is_natural_completion

    def after_operator_stop(self, *, finish_task: bool) -> None:
        """Signal `operator_interrupt` immediately after an operator pause or stop request."""
        _ = finish_task
        self.operator_interrupt.set()

    def notify_operator_interrupt(self) -> None:
        """Wake the lead loop immediately after operator steering or task revision updates."""
        self.operator_interrupt.set()

    def has_pending_lead_wakeup(self, lead_member: BaseAgent | None = None) -> bool:
        """Return whether persisted wake reasons, steering feedback, or unread lead mail await a turn."""
        if self.checkpoint.pending_wake_reasons or self.checkpoint.pending_feedback:
            return True
        if lead_member is not None and lead_member.inbox:
            return True
        lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        if lead_group is None:
            return False
        if lead_group.saved_inboxes:
            return True
        return any(bool(m.inbox) for m in lead_group.members_of_role(self.lead_role_cls))

    def notify_team_message_received(
        self,
        *,
        direct: bool,
        urgent: bool,
        target: str | None = None,
    ) -> None:
        """Persist `"team_message_received"` and wake the lead loop when unread mail is queued."""
        _ = target
        if not (direct or urgent) or self.lead_role_cls.role_name == "Checker":
            return
        lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        leads = lead_group.members_of_role(self.lead_role_cls) if lead_group is not None else []
        has_queued_mail = bool(lead_group is not None and lead_group.saved_inboxes) or any(
            bool(member.inbox) for member in leads
        )
        if not has_queued_mail and leads and all(m.state == AgentState.RUNNING for m in leads):
            return
        if "team_message_received" not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append("team_message_received")
            self.save_checkpoint()
        self.notify_operator_interrupt()

    async def wake_lead_member(
        self,
        wake_reason: str,
        message: str | None = None,
        *,
        steer: bool = False,
    ) -> None:
        """Deliver or buffer `message` for `lead_role_cls` and signal `operator_interrupt`."""
        lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        leads = lead_group.members_of_role(self.lead_role_cls) if lead_group is not None else []
        if message:
            delivered = False
            if leads:
                lead = leads[0]
                was_running = lead.state == AgentState.RUNNING
                inbox_before = len(lead.inbox)
                delivered = await self.deliver_agent_notice(
                    lead,
                    message,
                    sender=self.coordinator,
                    steer=steer,
                )
                if delivered and steer and was_running and len(lead.inbox) == inbox_before:
                    return
            if not delivered:
                previous_feedback = self.checkpoint.pending_feedback
                self.checkpoint.pending_feedback = (
                    f"{previous_feedback}\n\n{message}" if previous_feedback else message
                )
        if wake_reason not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append(wake_reason)
        self.save_checkpoint()
        self.notify_operator_interrupt()

    def persist_cycle_step(
        self,
        saved_cycle: Mapping[str, object],
        *,
        expected_steering_revision: int,
    ) -> None:
        """Persist `saved_cycle` into `pending_cycle_state` unless live mid-turn steering invalidated it."""
        if self.checkpoint.steering_revision == expected_steering_revision:
            self.checkpoint.pending_cycle_state = dict(saved_cycle)
        self.save_checkpoint()

    def start_resumable_cycle(
        self,
        agent: BaseAgent,
        *,
        revision_number: int,
        cycle_signature: list[object],
        next_review_number: int,
        path_key: str = "review_path",
    ) -> ResumableCycleSession:
        """Hydrate or initialize `pending_cycle_state` and `WatchdogReports` draft for one lead cycle."""
        started_steering_revision = int(self.checkpoint.steering_revision)
        saved_cycle: dict[str, object] = dict(self.checkpoint.pending_cycle_state)
        if saved_cycle.get("context_signature") != cycle_signature:
            saved_cycle = {
                "revision_number": int(revision_number),
                "context_signature": cycle_signature,
            }
            self.checkpoint.pending_cycle_state = dict(saved_cycle)

        saved_path = saved_cycle.get(path_key)
        saved_number = saved_cycle.get("review_number")
        if (
            isinstance(saved_path, str)
            and saved_path
            and isinstance(saved_number, int)
            and saved_number > 0
        ):
            review_number = saved_number
            reports_store = WatchdogReports(self.session_directory)
            rebased_candidate = Path(
                rebase_session_internal_path(
                    saved_path,
                    self.session_directory,
                    include_watchdog_reports=True,
                )
            )
            try:
                is_local_report = rebased_candidate.resolve().is_relative_to(
                    reports_store.directory.resolve()
                )
            except OSError:
                is_local_report = False
            if is_local_report and rebased_candidate.name not in set(
                reports_store.published_names()
            ):
                rebased_candidate.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                review_path = rebased_candidate
            else:
                review_number = reports_store.next_available_review_number(
                    agent.agent_name,
                    review_number,
                )
                saved_cycle["review_number"] = review_number
                review_path = reports_store.start_review(agent.agent_name, review_number)
            if str(review_path) != saved_path or saved_cycle.get("review_number") != saved_number:
                saved_cycle[path_key] = str(review_path)
                self.persist_cycle_step(
                    saved_cycle,
                    expected_steering_revision=started_steering_revision,
                )
        else:
            reports_store = WatchdogReports(self.session_directory)
            review_number = reports_store.next_available_review_number(
                agent.agent_name,
                next_review_number,
            )
            review_path = reports_store.start_review(
                agent.agent_name,
                review_number,
            )
            saved_cycle["review_number"] = review_number
            saved_cycle[path_key] = str(review_path)
            self.persist_cycle_step(
                saved_cycle,
                expected_steering_revision=started_steering_revision,
            )
        return ResumableCycleSession(
            self,
            agent,
            saved_cycle=saved_cycle,
            started_steering_revision=started_steering_revision,
            review_number=review_number,
            review_path=review_path,
        )

    async def relay_operator_intent_update(
        self,
        notice: str,
        *,
        sender: str = "coordinator",
    ) -> list[str]:
        """Wake an idle lead loop after an `operator_intent.md` update without preempting active turns."""
        _ = sender
        if not notice.strip() or self.shutting_down:
            return []
        if "operator_intent_updated" not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append("operator_intent_updated")
        self.save_checkpoint()
        self.notify_operator_interrupt()
        return []

    async def deliver_lead_steering(
        self,
        note: str,
        *,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        urgent: bool = False,
    ) -> None:
        """Persist verbatim + interpreted/expanded intent to `shared/operator_intent.md` and queue wake."""
        cleaned = note.strip()
        self.checkpoint.steering_revision += 1
        self.checkpoint.pending_cycle_state.clear()
        record_operator_intent(
            self.session_directory,
            source="User note (`Coordinator`)",
            note=cleaned,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
        )
        self.save_checkpoint()
        await self.wake_lead_member(
            "operator_steering",
            format_operator_steering_directive(
                cleaned,
                interpreted_intent=interpreted_intent,
                expanded_checks=expanded_checks,
            ),
            steer=urgent,
        )

    def live_protected_workspace_ids(self) -> set[str]:
        """Protect active or observed candidate checkouts during background workspace reclamation."""
        protected = super().live_protected_workspace_ids()
        for attr_name in ("active_candidate_id", "observing_candidate_id"):
            raw_val = getattr(self.checkpoint, attr_name, None)
            if isinstance(raw_val, str) and raw_val.strip():
                protected.add(raw_val.strip())
        return protected

    def sync_knowledge_policy_on_revision(
        self,
        previous: TaskRevision | None,
        current: TaskRevision | None,
    ) -> None:
        """Yield Watchdog knowledge and reflection cadence overrides when a newer revision edits `TaskConstraints`."""
        self._sync_checkpoint_cadence_overrides(
            ("knowledge_curation_interval", "watchdog_reflection_interval"),
            previous=previous,
            current=current,
        )

    async def execute_watchdog_steers(
        self,
        steers: Mapping[str, str],
        *,
        sender: str,
        preempt: bool = True,
    ) -> list[str]:
        """Deliver `Watchdog` guidance to `self.lead_role_cls` via queued `inbox` or `preempt_and_steer`."""
        delivered: list[str] = []
        queued_for_next_turn = False
        group = self.workgroups.ensure(self.lead_workgroup_name)
        live_members = tuple(
            m
            for m in group.members_of_role(cast(type[LeadT], self.lead_role_cls))
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name in self.watchdog_preemptable_role_names
        )
        members_by_full = {m.get_full_name(): m for m in live_members}
        saved_names = self.saved_workgroup_member_names(self.lead_workgroup_name)
        saved_by_full = {
            f"{self.lead_workgroup_name}/{short_name}": short_name
            for short_name in saved_names
            if f"{self.lead_workgroup_name}/{short_name}" not in members_by_full
        }
        root_wf = self.team_root_workflow()
        for raw_target, text in steers.items():
            target = raw_target.strip().strip("\"'`").strip()
            matched_full = resolve_canonical_member_target(target, tuple(members_by_full))
            member = members_by_full.get(matched_full) if matched_full is not None else None
            if member is not None:
                full_name = member.get_full_name()
                if preempt:
                    steered_in_turn = await member.preempt_and_steer(text, sender=sender)
                    delivered.append(full_name)
                    if not steered_in_turn:
                        queued_for_next_turn = True
                else:
                    root_wf.shared_docs.append_message(
                        sender=sender,
                        scope="member",
                        audience=full_name,
                        message=text,
                    )
                    if await self.deliver_agent_notice(
                        member,
                        text,
                        sender=sender,
                        steer=False,
                        recipient=full_name,
                    ):
                        delivered.append(full_name)
                        queued_for_next_turn = True
                continue
            if not preempt and saved_by_full:
                resolved_saved = resolve_canonical_member_target(target, tuple(saved_by_full))
                if resolved_saved is not None:
                    saved_short = saved_by_full[resolved_saved]
                    root_wf.shared_docs.append_message(
                        sender=sender,
                        scope="member",
                        audience=resolved_saved,
                        message=text,
                    )
                    group.stash_saved_inbox(
                        saved_short,
                        [{"sender": sender, "message": text, "recipient": resolved_saved}],
                    )
                    delivered.append(resolved_saved)
                    queued_for_next_turn = True
        if queued_for_next_turn:
            if "watchdog_queued_steer" not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append("watchdog_queued_steer")
            self.save_checkpoint()
            self.notify_operator_interrupt()
        return delivered

    def render_attached_sidecar_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        allowed_prefixes: tuple[str, ...],
        exploration_id: str | None = None,
        use_node_overlay: bool = True,
        shared_docs: Any = None,
        knowledge_store: Any = None,
        include_overview_report: bool = False,
        inherit_parent_node_context: bool = False,
    ) -> str:
        """Render an attached sidecar prompt across parent/overlay roots with `<1ms` fault rollback."""
        parent = getattr(self, "attached_parent", None)
        parent_dirs: tuple[Path, ...] = tuple(getattr(self, "parent_prompts_dirs", ()) or ())
        if (parent is not None or parent_dirs) and template.startswith(allowed_prefixes):
            eff_docs = shared_docs if shared_docs is not None else self.shared_docs
            eff_kb = knowledge_store if knowledge_store is not None else self.knowledge_store
            merged: dict[str, Any] = {
                "session_directory": self.session_directory,
                "workspaces_directory": self.workspaces_directory,
                "shared_directory": self.shared_directory,
                "shared_docs": eff_docs,
                "shared_cache": self.shared_cache,
                "knowledge_store": eff_kb,
                "frontier_brief_path": self.frontier_brief_path,
                "reference_sessions": self.reference_sessions,
                **self.extra_prompt_context(),
            }
            if include_overview_report:
                merged["overview_report_path"] = self.overview_report_path
            if (
                inherit_parent_node_context
                and parent is not None
                and exploration_id is not None
                and callable(ctx_hook := getattr(parent, "active_prompt_context", None))
            ):
                target_ws = merged.get("workspaces_directory", self.workspaces_directory)
                node_ctx = ctx_hook(exploration_id)
                if isinstance(node_ctx, Mapping):
                    merged.update(node_ctx)
                    merged.pop("overview_report_path", None)
                    merged["session_directory"] = self.session_directory
                    merged["workspaces_directory"] = target_ws
                    merged["shared_docs"] = eff_docs
            if context:
                merged.update(context)
            target_overlay = None
            eff_parent_dirs = tuple(Path(p).resolve() for p in parent_dirs)
            if parent is not None and callable(
                ov_hook := getattr(parent, "overlay_for_node", None)
            ):
                target_overlay = ov_hook(exploration_id if use_node_overlay else None)
                if target_overlay is not None and getattr(target_overlay, "prompts_dirs", None):
                    eff_parent_dirs = tuple(Path(p).resolve() for p in target_overlay.prompts_dirs)
                elif not eff_parent_dirs or use_node_overlay:
                    eff_parent_dirs = tuple(Path(p).resolve() for p in parent.prompts_dirs)
            own_dirs = tuple(Path(p).resolve() for p in self.prompts_dirs)
            if template.startswith("common/"):
                # Sidecars own `common/system.j2` and `common/user.j2`; parent `task-default`
                # base prompts must sit behind `self.prompts_dirs` so they never hijack the
                # sidecar's own contract or inject parent-session directories.
                search_dirs = tuple(dict.fromkeys((*own_dirs, *eff_parent_dirs)))
            else:
                search_dirs = tuple(dict.fromkeys((*eff_parent_dirs, *own_dirs)))
            try:
                return render_prompt_from_dirs(template, search_dirs, merged)
            except (TemplateError, TypeError, ValueError) as error:
                if (
                    parent is not None
                    and target_overlay is not None
                    and callable(rb_hook := getattr(parent, "rollback_overlay", None))
                ):
                    rb_hook(
                        target_overlay,
                        f"{self.workflow_name}.render_role_prompt({template})",
                        error,
                    )
                logger.warning(
                    "Falling back to built-in {} template {}: {}",
                    self.workflow_name,
                    template,
                    error,
                )
                return render_prompt_from_dirs(template, self.prompts_dirs, merged)
        return super().render_role_prompt(template, context, exploration_id=exploration_id)

    def _resolve_lead_watchdog_kick_target(
        self,
        target_member: str,
    ) -> tuple[Workgroup, LeadT | None, str | None]:
        """Resolve `(lead_workgroup, live_lead_or_none, unspawned_saved_short_or_none)` for Watchdog kicks."""
        target = target_member.strip().strip("\"'`").strip()
        group = self.workgroups.ensure(self.lead_workgroup_name)
        live_members = tuple(
            m
            for m in group.members_of_role(cast(type[LeadT], self.lead_role_cls))
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name in self.watchdog_preemptable_role_names
        )
        members_by_full = {m.get_full_name(): m for m in live_members}
        matched_full = resolve_canonical_member_target(target, tuple(members_by_full))
        if matched_full is not None and (member := members_by_full.get(matched_full)) is not None:
            return (group, member, None)
        saved_by_full = {
            f"{self.lead_workgroup_name}/{short_name}": short_name
            for short_name in self.saved_workgroup_member_names(self.lead_workgroup_name)
        }
        resolved_saved = resolve_canonical_member_target(target, tuple(saved_by_full))
        return (group, None, saved_by_full[resolved_saved] if resolved_saved is not None else None)

    async def _retire_unspawned_lead_watchdog_kick(
        self,
        group: Workgroup,
        saved_short: str,
        *,
        briefing: Turn1Briefing,
        reason: str,
    ) -> None:
        """Retire an unspawned `Lead` seat onto its `-2/-3` successor and publish updated team state."""
        from forersi.workflow_runtimes.handoffs.briefing import (
            retire_unspawned_member_onto_successor_seat,
        )

        next_short = await asyncio.to_thread(
            retire_unspawned_member_onto_successor_seat,
            self,
            group,
            saved_short,
            role_name=self.lead_role_cls.role_name,
            reason=reason,
            briefing=briefing,
            kind=briefing.kind,
        )
        self.set_saved_lead_agent_name(next_short)
        self.mark_prenode_cycle_settled()
        self.save_checkpoint()
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)
        self.operator_interrupt.set()

    async def _execute_lead_watchdog_pool_repair(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        reason: str,
        active_id_attr: str,
        on_demoted: Callable[[], Awaitable[object]] | None = None,
    ) -> dict[str, object]:
        """Shared Watchdog pool invalidation, `mature` demotion, and role-quota repair for Lead+Checker workflows."""
        invalidated, demoted = await asyncio.to_thread(
            self._apply_watchdog_pool_mutations,
            invalidate_node_ids=invalidate_node_ids,
            demote_mature_node_ids=demote_mature_node_ids,
            reason=reason,
            active_id_attr=active_id_attr,
        )
        updated_quotas = await self.apply_watchdog_role_quotas(
            role_quotas,
            required_role_names=(self.lead_role_cls.role_name, self.checker_role_cls.role_name),
        )
        if invalidated or demoted or updated_quotas:
            await asyncio.to_thread(self.save_checkpoint)
            if demoted and on_demoted is not None:
                await on_demoted()
            if demoted or updated_quotas:
                self.notify_knowledge_curation_progress()
            if updated_quotas:
                self.watchdog_wake.set()
            self.operator_interrupt.set()
        return {
            "invalidated_node_ids": invalidated,
            "demoted_mature_node_ids": demoted,
            "updated_role_quotas": updated_quotas,
        }

    async def notify_task_revision_updated(
        self,
        revision: TaskRevision,
        *,
        previous: TaskRevision | None = None,
    ) -> None:
        """Apply updated role quotas, retire idle over-quota members, and wake idle lead only on requirement deltas."""
        self.sync_knowledge_policy_on_revision(previous, revision)
        await self.apply_saved_task_quotas(revision)
        for wg_name, role_cls in dict.fromkeys(
            (
                (self.lead_workgroup_name, self.lead_role_cls),
                (self.checker_workgroup_name, self.checker_role_cls),
            )
        ):
            await self.retire_over_quota_workgroup_seats(wg_name, role_cls)
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)
        if callable(notify_kb := getattr(self, "notify_knowledge_curation_progress", None)):
            notify_kb()
        if isinstance(wd_wake := getattr(self, "watchdog_wake", None), asyncio.Event):
            wd_wake.set()
        if previous is not None and self.same_task_requirements(previous, revision):
            self.save_checkpoint()
            return
        if "task_revision_updated" not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append("task_revision_updated")
        self.save_checkpoint()
        self.notify_operator_interrupt()

    async def on_standby_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` quota changes and trim unspawned seats in `standby`."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        self.sync_knowledge_policy_on_revision(prior_revision, revision)
        await self.apply_saved_task_quotas(revision)
        for wg_name, role_cls in dict.fromkeys(
            (
                (self.lead_workgroup_name, self.lead_role_cls),
                (self.checker_workgroup_name, self.checker_role_cls),
            )
        ):
            await self.retire_over_quota_workgroup_seats(
                wg_name,
                role_cls,
                persist_checkpoint=not self.standby,
            )
        self.publish_agent_states(paused_all=self.standby)
        await sync_workflow_sidebar_panes(self)

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` updates (such as live UI budget/model edits)."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        await self.notify_task_revision_updated(revision, previous=prior_revision)
        self.request_report_refresh()

    def retire_active_candidates(self, reason: str) -> None:
        """Archive, retire, and reclaim unfinished candidate checkouts when the session concludes."""
        worker_reason = redact_worker_budget_figures(reason)
        if not self.exploration_pool.read_only:
            for item in self.exploration_pool.list():
                if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                    self.exploration_pool.update(
                        item.exploration_id,
                        status="retired",
                        branch_stop_reason=worker_reason,
                    )
        self.extra_retire_cleanup()
        if not self.exploration_pool.read_only:
            reclaim_retired_workspaces(
                self.exploration_pool,
                self.workspaces_directory,
                shared_cache=self.shared_cache,
            )

    def _reconcile_restored_workgroup_seats(self) -> None:
        """Reconcile modern and legacy `checkpoint.json` workgroup seats via `reconcile_checkpoint_seat_rosters`."""
        role_workgroups = tuple(
            dict.fromkeys(
                (
                    (self.lead_workgroup_name, self.lead_role_cls),
                    (self.checker_workgroup_name, self.checker_role_cls),
                )
            )
        )
        role_quota_caps: dict[str, int | None] | None = None
        if self.task.current_task is not None and not self.subworkflow_reparse_task:
            role_quota_caps = {
                role_cls.role_name.lower(): self._configured_role_quota_cap(role_cls)
                for _, role_cls in role_workgroups
            }
        discovered = (
            discover_saved_members(self.session_directory)
            if self.checkpoint.workgroup_members is None
            else set()
        )
        active_pairs, retired_pairs = reconcile_checkpoint_seat_rosters(
            self.checkpoint.model_dump(mode="json"),
            discovered_pairs=discovered,
            role_quota_caps=role_quota_caps,
        )
        for wg_name, ag_name in retired_pairs:
            if wg_name == self.config.GLOBAL_WORKGROUP_NAME:
                continue
            group = self.workgroups.ensure(wg_name)
            if f"{wg_name}/{ag_name}" in group.retired_records:
                group.consume_saved_member_name(ag_name)
            else:
                archive_unspawned_member_retirement(self, group, ag_name)
            if self.checkpoint.workgroup_members and wg_name in self.checkpoint.workgroup_members:
                self.checkpoint.workgroup_members[wg_name] = [
                    m for m in self.checkpoint.workgroup_members[wg_name] if m != ag_name
                ]
            if wg_name == self.lead_workgroup_name and self.saved_lead_agent_name == ag_name:
                setattr(self.checkpoint, self.lead_checkpoint_field, None)
            if wg_name == self.checker_workgroup_name and self.checkpoint.checker_name == ag_name:
                self.checkpoint.checker_name = None

        grouped_active: dict[str, list[str]] = {}
        for wg_name, ag_name in active_pairs:
            if wg_name != self.config.GLOBAL_WORKGROUP_NAME:
                grouped_active.setdefault(wg_name, []).append(ag_name)
        for wg_name, names in grouped_active.items():
            group = self.workgroups.ensure(wg_name)
            ordered = sorted(
                dict.fromkeys(names),
                key=lambda name: (
                    parse_member_seat_and_generation(name)[1],
                    parse_member_seat_and_generation(name)[2],
                    parse_member_seat_and_generation(name)[0],
                ),
            )
            for member_name in ordered:
                if (
                    not group.is_member_retired(member_name)
                    and member_name not in group.saved_member_names
                ):
                    group.saved_member_names.append(member_name)

        for wg_name, role_cls in role_workgroups:
            group = self.workgroups.workgroups_by_name.get(wg_name)
            role_prefix = role_cls.role_name.lower()
            first_match = (
                next(
                    (
                        name
                        for name in group.active_member_names()
                        if parse_member_seat_and_generation(name)[0] == role_prefix
                    ),
                    None,
                )
                if group is not None
                else None
            )
            if first_match is not None:
                assert group is not None
                group.saved_agent_names[role_cls.role_name] = first_match
                if wg_name == self.lead_workgroup_name and role_cls is self.lead_role_cls:
                    self.set_saved_lead_agent_name(first_match)
                if wg_name == self.checker_workgroup_name and role_cls is self.checker_role_cls:
                    self.checkpoint.checker_name = first_match
            else:
                if group is not None:
                    group.saved_agent_names.pop(role_cls.role_name, None)
                if wg_name == self.lead_workgroup_name and role_cls is self.lead_role_cls:
                    setattr(self.checkpoint, self.lead_checkpoint_field, None)
                if wg_name == self.checker_workgroup_name and role_cls is self.checker_role_cls:
                    self.checkpoint.checker_name = None

    def _calibrate_scheduler_seat_counters(self) -> None:
        """Align `agent_scheduler.agent_name_counters` with active/saved logical seat indices."""
        seats_by_prefix: dict[str, set[int]] = {}
        for wg_name, group in tuple(self.workgroups.items()):
            if wg_name == self.config.GLOBAL_WORKGROUP_NAME:
                if group.saved_agent_names.get(self.coordinator_role_cls.role_name):
                    role_low = self.coordinator_role_cls.role_name.lower()
                    self.agent_scheduler.agent_name_counters[role_low] = max(
                        self.agent_scheduler.agent_name_counters.get(role_low, 0),
                        1,
                    )
                continue
            for member_name in group.active_member_names(
                dormant_agents=frozenset(self.agent_scheduler.dormant_agents)
            ):
                prefix, seat_num, _ = parse_member_seat_and_generation(member_name)
                if prefix and seat_num >= 1:
                    seats_by_prefix.setdefault(prefix, set()).add(seat_num)
        for prefix, active_seats in seats_by_prefix.items():
            self.agent_scheduler.agent_name_counters[prefix] = max(active_seats)

    def restore_saved_checkpoint(self) -> None:
        """Restore saved member names, counters, interrupted confirmations, transcripts, and inboxes."""
        self.checkpoint = cast(
            "CheckpointT", load_pool_checkpoint(self.session_directory, self.checkpoint_cls)
        )
        if not self.exploration_pool.read_only:
            for item in self.exploration_pool.list():
                if item.exploration_id and item.status == "pending_confirmation":
                    self.exploration_pool.update(
                        item.exploration_id,
                        status=self.recover_interrupted_confirmation_status(item),
                    )
        self._restore_common_checkpoint_fields(
            self.checkpoint,
            coordinator_role_name=self.coordinator_role_cls.role_name,
        )
        self._reconcile_restored_workgroup_seats()
        self._calibrate_scheduler_seat_counters()
        self.after_checkpoint_restored()

    def telemetry_progress_lines(self) -> tuple[str, ...]:
        """Return optional workflow-owned progress bullets projected into `telemetry_summary.json`."""
        return ()

    def snapshot_checkpoint_for_save(self) -> CheckpointT | None:
        """Refresh `self.checkpoint` in memory from live workgroup and coordinator state on the event loop."""
        if self.standby or self.storage_abandoned:
            return None
        retired_records = self._collect_checkpoint_retired_records(self.checkpoint.retired_records)
        self._calibrate_scheduler_seat_counters()
        workgroup_members = self.workgroups.snapshot_member_names(
            exclude_workgroups=(self.config.GLOBAL_WORKGROUP_NAME,),
        )
        lead_prefix = self.lead_role_cls.role_name.lower()
        lead_members = [
            name
            for name in workgroup_members.get(self.lead_workgroup_name, ())
            if parse_member_seat_and_generation(name)[0] == lead_prefix
        ]
        next_lead_name = (
            lead_members[0]
            if lead_members
            else (
                saved_lead
                if (saved_lead := self.saved_lead_agent_name)
                and f"{self.lead_workgroup_name}/{saved_lead}" not in retired_records
                else None
            )
        )
        if self.has_distinct_checker_role:
            checker_prefix = self.checker_role_cls.role_name.lower()
            checker_members = [
                name
                for name in workgroup_members.get(self.checker_workgroup_name, ())
                if parse_member_seat_and_generation(name)[0] == checker_prefix
            ]
            next_checker_name = (
                checker_members[0]
                if checker_members
                else (
                    saved_ck
                    if (saved_ck := self.checkpoint.checker_name)
                    and parse_member_seat_and_generation(saved_ck)[0] == checker_prefix
                    and f"{self.checker_workgroup_name}/{saved_ck}" not in retired_records
                    else None
                )
            )
        else:
            next_checker_name = None
        coordinator_role = self.coordinator_role_cls.role_name
        checkpoint_updates: dict[str, object] = {
            "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
            "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                coordinator_role,
                self.checkpoint.coordinator_name,
            ),
            self.lead_checkpoint_field: next_lead_name,
            "checker_name": next_checker_name,
            "workgroup_members": workgroup_members,
            "pending_agent_inboxes": self.workgroups.snapshot_pending_inboxes(),
            "retired_records": retired_records,
            "coordinator_decision_log": list(self.coordinator_decision_log),
            "coordinator_open_watchpoints": list(self.coordinator_open_watchpoints),
        }
        self.checkpoint = self.checkpoint.model_copy(update=checkpoint_updates)
        return self.checkpoint

    def flush_checkpoint_snapshot(self, snapshot: CheckpointT) -> None:
        """Write an immutable `snapshot` of `self.checkpoint` and active elapsed time atomically to disk."""
        if self.standby or self.storage_abandoned:
            return
        self.task.flush_elapsed()
        save_pool_checkpoint(self.session_directory, snapshot)
        if self.has_owned_exploration_pool():
            write_workflow_telemetry_summary(
                self.session_directory,
                self.telemetry_progress_lines(),
                uses_experimenter="Experimenter" in self.agent_roles,
            )

    def save_checkpoint(self) -> None:
        """Persist `self.checkpoint` and active elapsed runtime atomically to `checkpoint.json`."""
        snapshot = self.snapshot_checkpoint_for_save()
        if snapshot is not None:
            self.flush_checkpoint_snapshot(snapshot)


class ResumableCycleSession:
    """Crash-safe, steering-invalidated multi-step prompt runner for `LeadCheckerPoolWorkflow` roles.

    Flow:
        `workflow.start_resumable_cycle(...)`
          --> match or reset `checkpoint.pending_cycle_state` against `cycle_signature`
          --> restore or allocate `WatchdogReports.start_review(agent_name, review_number)`
          --> `run_step(...)`:
                +-- cached dict in `saved_cycle` --> `model_cls.model_validate` (zero LLM spend)
                +-- otherwise --> prepend `common/user.j2` once -> `agent.ask(...)` -> `persist_cycle_step`
    """

    def __init__(
        self,
        workflow: LeadCheckerPoolWorkflow[Any],
        agent: BaseAgent,
        *,
        saved_cycle: dict[str, object],
        started_steering_revision: int,
        review_number: int,
        review_path: Path,
    ) -> None:
        """Bind active `workflow`, lead `agent`, hydrated `saved_cycle`, and `review_path`."""
        self.workflow = workflow
        self.agent = agent
        self.saved_cycle = saved_cycle
        self.started_steering_revision = started_steering_revision
        self.review_number = review_number
        self.review_path = review_path
        self.state_card_path = (
            workflow.session_directory
            / workflow.config.RUNTIME_DIR_NAME
            / workflow.config.WORKFLOW_RUNTIME_DIR_NAME
            / "cycle_state_card.md"
        ).resolve()
        self.header_emitted = False

    def read_carryover_items(self) -> list[str]:
        """Parse persisted `## Carryover Open Items` bullets from `self.state_card_path` if present."""
        if not self.state_card_path.is_file():
            return []
        try:
            text = self.state_card_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        items: list[str] = []
        in_carryover = False
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("## "):
                in_carryover = stripped == "## Carryover Open Items"
                continue
            if in_carryover and stripped.startswith("- "):
                cleaned = stripped[2:].strip()
                if cleaned and cleaned not in items:
                    items.append(cleaned)
        return items

    def write_state_card(
        self,
        lines: Sequence[str],
        *,
        carryover_items: Sequence[str] | None = None,
        max_bytes: int = 2500,
    ) -> Path:
        """Persist `<=2.5 KB` `cycle_state_card.md` keeping `## Active Cycle` and `## Carryover Open Items`."""
        resolved_carryover = (
            self.read_carryover_items()
            if carryover_items is None
            else list(
                dict.fromkeys(
                    " ".join(str(entry).split())[:180]
                    for entry in carryover_items
                    if str(entry).strip()
                )
            )
        )
        active_lines = [line.rstrip() for line in lines if line is not None and line.strip()]
        if not active_lines:
            active_lines = ["- (no active cycle details)"]
        rendered = format_bounded_state_card(
            active_lines=active_lines,
            carryover_items=resolved_carryover,
            max_bytes=max(256, max_bytes),
        )
        self.state_card_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(self.state_card_path, rendered)
        return self.state_card_path

    async def run_step[ModelT: BaseModel](
        self,
        cache_key: str | None,
        model_cls: type[ModelT],
        *,
        template: str,
        context: Mapping[str, object],
        step: str,
        retry_prompt: str,
        validate: StepModelValidator[ModelT] | None = None,
        on_restored: Callable[[ModelT], ModelT | None] | None = None,
        prompt_tail_builder: Callable[[str], str | Awaitable[str]] | None = None,
    ) -> ModelT:
        """Restore `cache_key` from `saved_cycle` if valid, or execute `agent.ask` and checkpoint it."""
        if cache_key is not None:
            raw_cached = self.saved_cycle.get(cache_key)
            if isinstance(raw_cached, dict):
                try:
                    restored = model_cls.model_validate(raw_cached)
                    if on_restored is not None:
                        replaced = on_restored(restored)
                        if replaced is not None:
                            restored = replaced
                    return restored
                except (ValidationError, ToolError) as error:
                    logger.warning(
                        "Evicting stale cached cycle step {} on {}: {}",
                        cache_key,
                        self.agent.get_full_name(),
                        error,
                    )
                    self.saved_cycle.pop(cache_key, None)
                    self.workflow.persist_cycle_step(
                        self.saved_cycle,
                        expected_steering_revision=self.started_steering_revision,
                    )
        rendered_step = self.workflow.render_role_prompt(template, dict(context))
        prompt = self.prefix_user_header_once(rendered_step)
        if prompt_tail_builder is not None:
            tail_result = prompt_tail_builder(prompt)
            prompt = await tail_result if inspect.isawaitable(tail_result) else tail_result
        result = await self.agent.ask(
            prompt,
            model_cls,
            step=step,
            validate=validate,
            retry_prompt=retry_prompt,
        )
        if cache_key is not None:
            self.saved_cycle[cache_key] = result.model_dump(mode="json")
            self.workflow.persist_cycle_step(
                self.saved_cycle,
                expected_steering_revision=self.started_steering_revision,
            )
        return result

    def prefix_user_header_once(self, rendered_step: str) -> str:
        """Prepend `common/user.j2` to the first uncached LLM step executed during this wakeup."""
        if self.header_emitted:
            return rendered_step
        self.header_emitted = True
        user_header = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": self.agent.workgroup.workgroup_name,
                "viewer_member": self.agent.get_full_name(),
            },
        )
        return merge_prompts([user_header, rendered_step])


def pool_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )


def load_pool_checkpoint[CheckpointT: LeadCheckerCheckpoint](
    session_directory: Path,
    checkpoint_cls: type[CheckpointT],
) -> CheckpointT:
    """Read `checkpoint_cls` from `<session>/runtime/workflow/checkpoint.json` (or default if absent)."""
    path = pool_checkpoint_path(session_directory)
    if not path.is_file():
        return checkpoint_cls()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return checkpoint_cls.model_validate(raw)


def save_pool_checkpoint(session_directory: Path, checkpoint: BaseModel) -> None:
    """Atomically write `checkpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    path = pool_checkpoint_path(session_directory)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        path,
        json.dumps(checkpoint.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
    )


async def submit_lead_checker_task(
    task_submission: TaskSubmission | None,
    submission_file: str | None = None,
    *,
    workflow: LeadCheckerPoolWorkflow[Any],
    role_guidance: str,
) -> dict[str, int]:
    """Validate 3-role `Coordinator` + `Lead` + `Checker` allocations and publish `task_submission`."""
    resolved_submission = resolve_coordinator_task_submission(
        task_submission,
        submission_file,
        session_directory=workflow.session_directory,
    )
    roles = resolved_submission.agent_team.roles
    coordinator_role = workflow.coordinator_role_cls.role_name
    lead_role = workflow.lead_role_cls.role_name
    checker_role = workflow.checker_role_cls.role_name
    if coordinator_role in roles:
        raise ToolError(
            f"Task declaration was not accepted: omit {coordinator_role} from agent_team.roles "
            f"({coordinator_role} uses the session's entry --harness / --model / --effort)."
        )
    allowed_roles = {
        *workflow.agent_scheduler.role_classes,
        *workflow.agent_scheduler.companion_role_names,
    }
    for role_name in roles:
        if role_name not in allowed_roles:
            available = ", ".join(sorted(allowed_roles))
            raise ToolError(
                f"Task declaration was not accepted: Unknown agent role {role_name!r}. "
                f"Available roles in `{workflow.workflow_name}`: {available} {role_guidance}"
            )

    has_any_lead = any(
        any(item.quota != 0 for item in roles.get(role_name, ()))
        for role_name in (lead_role, checker_role)
    )
    if not has_any_lead:
        role_label = (
            f"`{checker_role}`"
            if lead_role == checker_role
            else f"`{lead_role}` and `{checker_role}`"
        )
        raise ToolError(
            "Task declaration was not accepted: allocate at least one non-zero quota for "
            f"{role_label} in `agent_team.roles`."
        )

    effective_roles = workflow.effective_team_roles(roles)
    for required_role in (lead_role, checker_role):
        if not any(item.quota != 0 for item in effective_roles.get(required_role, ())):
            raise ToolError(
                f"Task declaration was not accepted: agent_team.roles.{required_role} "
                "must contain at least one non-zero allocation."
            )

    had_prior_task = workflow.task.current_task is not None
    previous, revision = await commit_coordinator_task_submission(
        workflow,
        resolved_submission,
        effective_roles,
    )
    await workflow.activate_from_coordinator()
    if had_prior_task:
        await workflow.notify_task_revision_updated(revision, previous=previous)
    else:
        workflow.notify_operator_interrupt()
    return {"revision_number": revision.revision_number}


async def steer_lead_member_tool(
    note: str,
    *,
    interpreted_intent: str | None = None,
    expanded_checks: list[str] | None = None,
    urgent: bool = False,
    workflow: LeadCheckerPoolWorkflow[Any],
) -> dict[str, str]:
    """Validate active task state and deliver an operator steering note to `workflow.lead_role_cls`."""
    lead_role = workflow.lead_role_cls.role_name
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError(f"Submit a task with `submit_task` before steering {lead_role}.")
    await workflow.activate_from_coordinator()
    await workflow.deliver_lead_steering(
        note,
        interpreted_intent=interpreted_intent,
        expanded_checks=expanded_checks,
        urgent=urgent,
    )
    return {"steered": note}


def format_bounded_state_card(
    *,
    active_lines: Sequence[str],
    carryover_items: Sequence[str],
    max_bytes: int,
) -> str:
    """Format `## Active Cycle` and `## Carryover Open Items` within `max_bytes` without losing tail fields."""

    def render_sections(active_section_lines: Sequence[str], carry_lines: Sequence[str]) -> str:
        blocks = ["## Active Cycle", *active_section_lines]
        if carry_lines:
            blocks.extend(["", "## Carryover Open Items", *(f"- {item}" for item in carry_lines)])
        return "\n".join(blocks).rstrip() + "\n"

    active_list = list(active_lines)
    carry_list = list(carryover_items[:12])
    full_text = render_sections(active_list, carry_list)
    if len(full_text.encode("utf-8")) <= max_bytes:
        return full_text

    carry_budget = int(max_bytes * 0.45) if carry_list else 0
    kept_carry: list[str] = []
    if carry_list:
        used_carry = len(b"\n\n## Carryover Open Items\n")
        for item in carry_list:
            clipped = utf8_clip(item, 140)
            line_bytes = len(f"- {clipped}\n".encode())
            if used_carry + line_bytes > carry_budget and kept_carry:
                break
            kept_carry.append(clipped)
            used_carry += line_bytes

    carry_block_bytes = (
        len(
            ("\n\n## Carryover Open Items\n" + "\n".join(f"- {c}" for c in kept_carry)).encode(
                "utf-8"
            )
        )
        if kept_carry
        else 0
    )
    active_budget = max(128, max_bytes - carry_block_bytes - len(b"## Active Cycle\n\n"))
    if len(active_list) <= 2:
        per_line = max(48, active_budget // max(1, len(active_list)))
        kept_active = [utf8_clip(line, per_line) for line in active_list]
    else:
        head_line = utf8_clip(active_list[0], min(220, active_budget // 3))
        tail_line = utf8_clip(active_list[-1], min(220, active_budget // 3))
        middle_budget = active_budget - len(f"{head_line}\n{tail_line}\n".encode())
        kept_middle: list[str] = []
        used_middle = 0
        omitted_middle = False
        for mid_line in active_list[1:-1]:
            clipped = utf8_clip(mid_line, 200)
            line_bytes = len(f"{clipped}\n".encode())
            if used_middle + line_bytes + 24 > middle_budget:
                omitted_middle = True
                break
            kept_middle.append(clipped)
            used_middle += line_bytes
        kept_active = [
            head_line,
            *kept_middle,
            *(["- ...(middle lines omitted)"] if omitted_middle else []),
            tail_line,
        ]

    result = render_sections(kept_active, kept_carry)
    while len(result.encode("utf-8")) > max_bytes and len(kept_carry) > 1:
        kept_carry.pop()
        result = render_sections(kept_active, kept_carry)
    while len(result.encode("utf-8")) > max_bytes and len(kept_active) > 1:
        kept_active.pop(max(0, len(kept_active) - 2))
        result = render_sections(kept_active, kept_carry)
    if len(result.encode("utf-8")) > max_bytes:
        result = utf8_clip(result.rstrip(), max_bytes - 1) + "\n"
    return result
