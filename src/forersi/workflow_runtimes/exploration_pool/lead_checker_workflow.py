# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared 3-role (`Coordinator` + `Lead` + blind `Checker`) workflow orchestration skeleton.

Workflows built around one continuous warm lead role paired with an independent blind `Checker`
(such as `RsiDefaultWorkflow`, `ForersiMaintainWorkflow`, and attached/standalone sidecars) subclass
`LeadCheckerPoolWorkflow`. Orthogonal mechanics live in sibling deep modules:
  - `cycle_checkpoint.py`: `LeadCheckerCheckpoint` persistence, seat-roster reconciliation,
    `ResumableCycleSession`, and `<= 2.5 KB` tail-preserving `cycle_state_card.md`
  - `lead_failover.py`: cross-family seat provisioning, over-quota retirement, quota failover,
    boundary lead rotation, and `run_resilient_checker_turn`
  - `lead_tools.py`: `submit_lead_checker_task` and `steer_lead_member_tool`
"""

from __future__ import annotations

import asyncio
import json
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from jinja2 import TemplateError
from loguru import logger

from forersi.agent_runtimes.usage.store import resolve_canonical_member_target
from forersi.config import WorkflowConfig
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import (
    run_resident_coordinator_loop,
)
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CYCLE_STATE_CARD_FILENAME,
    LeadCheckerCheckpoint,
    ResumableCycleSession,
    build_checkpoint_snapshot,
    build_paused_checkpoint_members,
    build_saved_live_member_states,
    build_saved_workgroup_member_names,
    build_uninstantiated_member_state_specs,
    calibrate_scheduler_seat_counters,
    flush_checkpoint_snapshot,
    load_pool_checkpoint,
    reconcile_restored_workgroup_seats,
    reset_paused_stop_checkpoint,
)
from forersi.workflow_runtimes.exploration_pool.lead_failover import (
    build_quota_failover_briefing,
    ensure_role_member,
    failover_exhausted_agent,
    infer_preferred_peer_family,
    normalize_lead_checker_team_roles,
    retire_over_quota_workgroup_seats,
    rotate_lead_if_needed,
    run_resilient_checker_turn,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    format_operator_steering_directive,
    record_operator_intent,
)
from forersi.workflow_runtimes.exploration_pool.pool_lifecycle import (
    collect_checkpoint_retired_records,
    prompt_coordinator_for_resume_decision,
    restore_common_checkpoint_fields,
    start_coordinator_or_standby,
    watch_resume_requests,
    watch_stop_requests,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskStop
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow
from forersi.workflow_runtimes.exploration_pool.team_quotas import (
    sync_checkpoint_cadence_overrides,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    HandoffSection,
    Turn1Briefing,
    retire_unspawned_member_onto_successor_seat,
)
from forersi.workflow_runtimes.handoffs.turn_errors import AgentQuotaExhaustedError
from forersi.workflow_runtimes.knowledge.shared_docs import SharedDocs
from forersi.workflow_runtimes.monitoring.budget_pacing import redact_worker_budget_figures
from forersi.workflow_runtimes.monitoring.member_snapshot import SavedMemberSpec
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.runtime.agent_scheduler import (
    AgentAllocation,
    AllocationProfileTuple,
    ModelSettings,
)
from forersi.workflow_runtimes.runtime.run_settlement import (
    drain_tasks_uncancelled,
    run_teardown_sequence,
)
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.reclamation import reclaim_retired_workspaces

__all__ = [
    "LeadCheckerPoolWorkflow",
]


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
        self.preferred_role_settings: dict[str, tuple[ModelSettings, AllocationProfileTuple]] = {}

    # ------------------------------------------------------------------
    # Top-level lifecycle, session validation, and teardown
    # ------------------------------------------------------------------

    @abstractmethod
    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the continuous lead-role + blind `Checker` domain loop while the session is active."""

    async def after_lead_subflow(self) -> None:
        """Run optional cleanup (such as stopping managed inner sessions) when `run_lead_subflow` exits."""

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
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Return workflow-specific `checkpoint` field resets applied on offline terminal stop."""
        return {}

    @classmethod
    def reset_paused_stop_checkpoint(cls, session_directory: Path) -> None:
        reset_paused_stop_checkpoint(
            session_directory,
            cls.checkpoint_cls,
            cls.extra_paused_checkpoint_reset(),
        )

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume recovery, and `run_lead_subflow`."""
        if not self.has_owned_exploration_pool():
            self.release_unowned_empty_exploration_pool()
        if self.resume or self.standby:
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.team_quotas.apply_saved_task_quotas(self.task.current_task)
            self.restore_saved_checkpoint()
        if self.shutting_down or self.stop_requested.is_set():
            return await self._settle_early_stop()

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
            else await start_coordinator_or_standby(
                self,
                self.coordinator_role_cls,
                workspace_id,
                saved_coordinator_name=self.checkpoint.coordinator_name,
            )
        )

        if not self.standby and not needs_operator_update:
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.team_quotas.apply_saved_task_quotas(self.task.current_task)
                self.was_activated = True
                self.active_event.set()
                self.report_publisher.request_workspace_reclamation()
            elif self.config.task is not None:
                self.was_activated = True
                self.active_event.set()
                self.report_publisher.request_workspace_reclamation()

        self.subflow_tasks.create_task(watch_stop_requests(self))
        self.subflow_tasks.create_task(watch_resume_requests(self))
        if self.has_owned_exploration_pool():
            self.subflow_tasks.create_task(self.report_publisher.run_report_publisher_loop())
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
            self.subflow_tasks.create_task(prompt_coordinator_for_resume_decision(self))

        await self.wait_until_active()
        if self.shutting_down or self.stop_requested.is_set():
            return await self._settle_early_stop()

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
            return await self._settle_early_stop()

        self.was_activated = True
        self.can_clear_task_stop = False
        self.task.start_clock()
        for wg_name, role_cls in self.managed_role_workgroups:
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
                if self.run_settlement.is_completed:
                    concluded_reason = (
                        task_stop.reason if task_stop is not None else self.session_concluded_reason
                    )
                    self.retire_active_candidates(concluded_reason)
                    self.workgroups.clear_pending_inboxes()
                    self.save_checkpoint()
                elif self.run_settlement.kind == "paused" and primary_exc is None:
                    if task_stop is not None and not task_stop.is_budget_limit:
                        self.retire_active_candidates(task_stop.reason)
                        self.workgroups.clear_pending_inboxes()
                    self.save_checkpoint()
                elif (
                    isinstance(primary_exc, asyncio.CancelledError)
                    and not self.standby
                    and not self.run_settlement.is_latched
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

        return None if self.run_settlement.is_completed else WorkflowState.STOPPED

    async def close_workflow(self) -> None:
        """Persist checkpoint, freeze the active task clock, and wake waiting monitors on shutdown."""
        if self.was_activated and not self.standby and not self.storage_abandoned:
            self.exploration_pool.clear_open_active_work_spans()
            self.save_checkpoint()
        await super().close_workflow()
        self.closeout_verdict_event.set()
        self.operator_interrupt.set()

    # ------------------------------------------------------------------
    # Read-only role, pool, closeout, and UI/handoff queries
    # ------------------------------------------------------------------

    @property
    def has_distinct_checker_role(self) -> bool:
        """Return `True` when `checker_role_cls` or `checker_workgroup_name` is distinct from `lead`."""
        return not (
            self.checker_role_cls is self.lead_role_cls
            and self.checker_workgroup_name == self.lead_workgroup_name
        )

    @property
    def managed_role_workgroups(self) -> tuple[tuple[str, type[BaseAgent]], ...]:
        """Return deduplicated `(workgroup_name, role_cls)` pairs owned by this workflow."""
        return tuple(
            dict.fromkeys(
                (
                    (self.lead_workgroup_name, self.lead_role_cls),
                    (self.checker_workgroup_name, self.checker_role_cls),
                )
            )
        )

    @property
    def saved_lead_agent_name(self) -> str | None:
        """Read the saved lead agent name (`supervisor_name` / `maintainer_name`) from `checkpoint`."""
        saved_name = getattr(self.checkpoint, self.lead_checkpoint_field, None)
        return str(saved_name) if isinstance(saved_name, str) and saved_name else None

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

    def recover_interrupted_confirmation_status(self, item: ExplorationItem) -> str:
        """Choose the status restored when `item` was left in `'pending_confirmation'` at crash/pause."""
        _ = item
        return "exploring"

    def lead_saved_idle_state(self) -> str:
        """Return the running idle state (`'waiting'` or `'sleeping'`) for an uninstantiated lead member."""
        return "sleeping"

    def telemetry_progress_lines(self) -> tuple[str, ...]:
        """Return optional workflow-owned progress bullets projected into `telemetry_summary.json`."""
        return ()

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

    def is_member_in_blind_check(self, target_member: str) -> bool:
        """Return `True` when the lead member is awaiting an in-flight blind `Checker` verdict."""
        if getattr(self.checkpoint, "blind_check_candidate_id", None):
            return True
        if getattr(self.checkpoint, "current_stage", None) == "blind_check":
            return True
        _, member, _ = self._resolve_lead_watchdog_kick_target(target_member)
        return bool(member is not None and getattr(member, "awaiting_blind_check", False))

    def is_concluding_as_completed(
        self,
        active_exception: BaseException | None = None,
    ) -> bool:
        """Return whether `LeadCheckerPoolWorkflow.run_workflow` is concluding naturally (`None`)."""
        if self.run_settlement.is_latched:
            return self.run_settlement.is_completed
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

    def saved_live_member_states(self) -> dict[tuple[str, str], str]:
        """Return `(workgroup_name, agent_name) -> state` for all active uninstantiated members."""
        return build_saved_live_member_states(self)

    def saved_workgroup_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved or reserved lead/checker member names awaiting lazy instantiation."""
        return build_saved_workgroup_member_names(
            self,
            workgroup_name,
            inherited_names=super().saved_workgroup_member_names(workgroup_name),
        )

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

    def uninstantiated_member_state_specs(self) -> Sequence[SavedMemberSpec]:
        """Return pure in-memory specs for saved lead/checker members not yet spawned."""
        return build_uninstantiated_member_state_specs(self)

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        return build_paused_checkpoint_members(self)

    def live_protected_workspace_ids(self) -> set[str]:
        """Protect active or observed candidate checkouts during background workspace reclamation."""
        protected = super().live_protected_workspace_ids()
        for attr_name in ("active_candidate_id", "observing_candidate_id"):
            raw_val = getattr(self.checkpoint, attr_name, None)
            if isinstance(raw_val, str) and raw_val.strip():
                protected.add(raw_val.strip())
        return protected

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize `runtime/workflow/cycle_state_card.md` ahead of generic session files."""
        if agent.role_name == "Checker":
            return ()
        state_card = self.workflow_runtime_directory / CYCLE_STATE_CARD_FILENAME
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
        state_card = self.workflow_runtime_directory / CYCLE_STATE_CARD_FILENAME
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

    # ------------------------------------------------------------------
    # Team provisioning, quota failover, and resilient Checker delegates
    # ------------------------------------------------------------------

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize allocations so both `lead_role_cls` and `checker_role_cls` hold active quota."""
        return normalize_lead_checker_team_roles(self, roles)

    def preferred_peer_family(self, peer_group_name: str, peer_cls: type[BaseAgent]) -> str | None:
        """Return the model family of `peer_cls` so `Lead` and `Checker` diversify across vendors."""
        return infer_preferred_peer_family(self, peer_group_name, peer_cls)

    async def ensure_lead_member(self, workspace_id: str) -> LeadT:
        """Ensure one live quota-eligible `lead_role_cls` member in `lead_workgroup_name`."""
        lead = await ensure_role_member(
            self,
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
        checker = await ensure_role_member(
            self,
            workspace_id,
            workgroup_name=self.checker_workgroup_name,
            role_cls=self.checker_role_cls,
            peer_workgroup_name=self.lead_workgroup_name,
            peer_cls=self.lead_role_cls,
            saved_name=self.checkpoint.checker_name,
        )
        self.checkpoint.checker_name = checker.agent_name
        return cast("CheckerT", checker)

    def build_quota_failover_briefing(
        self,
        exhausted_agent: BaseAgent,
        *,
        reason: str,
    ) -> Turn1Briefing:
        """Build a 4D `kind='boundary'` Turn-1 handoff briefing before quota failover onto `-2/-3`."""
        return build_quota_failover_briefing(self, exhausted_agent, reason=reason)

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
        return await retire_over_quota_workgroup_seats(
            self,
            workgroup_name,
            role_cls,
            exclude_members=exclude_members,
            sync_extra_tools=sync_extra_tools,
            persist_checkpoint=persist_checkpoint,
        )

    async def failover_exhausted_agent(
        self,
        error: AgentQuotaExhaustedError,
        *,
        required_roles: tuple[type[BaseAgent], ...],
        fallback_agent: BaseAgent | None = None,
        sync_target_scheduler: Any | None = None,
    ) -> bool:
        """Mark the exhausted agent's model depleted; replace onto `-2/-3` with 4D heritage when backup quota exists."""
        return await failover_exhausted_agent(
            self,
            error,
            required_roles=required_roles,
            fallback_agent=fallback_agent,
            sync_target_scheduler=sync_target_scheduler,
        )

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
        return await rotate_lead_if_needed(
            self,
            agent,
            next_reasons=next_reasons,
            allow_active_worktree_relay=allow_active_worktree_relay,
            force_relay=force_relay,
            relay_reason=relay_reason,
            relay_briefing=relay_briefing,
        )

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
        """Execute `invoke(checker)` with bounded wall-clock/local respawns and quota failover."""
        return await run_resilient_checker_turn(
            self,
            workspace_id,
            invoke,
            explicit_checker=explicit_checker,
            acquire_checker=acquire_checker,
            release_checker=release_checker,
            retire_faulted_checker=retire_faulted_checker,
            on_acquired=on_acquired,
            on_attempt_end=on_attempt_end,
            after_quota_failover=after_quota_failover,
            sync_target_scheduler=sync_target_scheduler,
            is_stopping=is_stopping,
            retry_delay_seconds=retry_delay_seconds,
        )

    # ------------------------------------------------------------------
    # Closeout handshake, steering/wakeup coordination, and checkpoints
    # ------------------------------------------------------------------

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

    def set_saved_lead_agent_name(self, agent_name: str) -> None:
        """Record `agent_name` onto `checkpoint.<lead_checkpoint_field>`."""
        setattr(self.checkpoint, self.lead_checkpoint_field, agent_name)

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

    def extra_retire_cleanup(self) -> None:
        """Run optional workflow-specific state resets during `retire_active_candidates`."""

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

    async def activate_from_coordinator(
        self,
        *,
        preserve_pause_at_cost: bool = False,
    ) -> None:
        """Transition out of `standby` (when needed), restore quotas, and wake `wait_until_active`."""
        if self.task.current_task is not None:
            await self.team_quotas.apply_saved_task_quotas(self.task.current_task)
        await super().activate_from_coordinator(preserve_pause_at_cost=preserve_pause_at_cost)

    async def wait_for_terminal_stop(self) -> None:
        """Block until either `Task.wait_for_stop()` latches or an operator stop is requested."""
        await self.wait_for_first_signal(
            self.task.wait_for_stop(),
            self.stop_requested.wait(),
        )

    def after_operator_stop(self, *, finish_task: bool) -> None:
        """Signal `operator_interrupt` immediately after an operator pause or stop request."""
        _ = finish_task
        self.operator_interrupt.set()

    def notify_operator_interrupt(self) -> None:
        """Wake the lead loop immediately after operator steering or task revision updates."""
        self.operator_interrupt.set()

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
        return ResumableCycleSession.start(
            self,
            agent,
            revision_number=revision_number,
            cycle_signature=cycle_signature,
            next_review_number=next_review_number,
            path_key=path_key,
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

    def sync_knowledge_policy_on_revision(
        self,
        previous: TaskRevision | None,
        current: TaskRevision | None,
    ) -> None:
        """Yield Watchdog knowledge and reflection cadence overrides when a newer revision edits `TaskConstraints`."""
        sync_checkpoint_cadence_overrides(
            self,
            ("knowledge_curation_interval", "watchdog_reflection_interval"),
            previous=previous,
            current=current,
        )

    async def notify_task_revision_updated(
        self,
        revision: TaskRevision,
        *,
        previous: TaskRevision | None = None,
    ) -> None:
        """Apply updated role quotas, retire idle over-quota members, and wake idle lead only on requirement deltas."""
        self.sync_knowledge_policy_on_revision(previous, revision)
        await self.team_quotas.apply_saved_task_quotas(revision)
        for wg_name, role_cls in self.managed_role_workgroups:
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
        await self.team_quotas.apply_saved_task_quotas(revision)
        for wg_name, role_cls in self.managed_role_workgroups:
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
        restore_common_checkpoint_fields(
            self,
            self.checkpoint,
            coordinator_role_name=self.coordinator_role_cls.role_name,
        )
        reconcile_restored_workgroup_seats(self)
        calibrate_scheduler_seat_counters(self)
        self.after_checkpoint_restored()

    def snapshot_checkpoint_for_save(self) -> CheckpointT | None:
        """Refresh `self.checkpoint` in memory from live workgroup and coordinator state on the event loop."""
        if self.standby or self.storage_abandoned:
            return None
        retired_records = collect_checkpoint_retired_records(self, self.checkpoint.retired_records)
        return build_checkpoint_snapshot(self, retired_records=retired_records)

    def _build_checkpoint_flush(self, snapshot: CheckpointT) -> Callable[[], None]:
        """Serialize `snapshot`, elapsed clock, and optional telemetry lines purely on the event loop."""
        checkpoint_json = (
            json.dumps(snapshot.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
        )
        elapsed_snapshot = self.task.snapshot_elapsed_json()
        telemetry_lines: tuple[str, ...] | None = (
            tuple(self.telemetry_progress_lines()) if self.has_owned_exploration_pool() else None
        )
        return lambda: flush_checkpoint_snapshot(
            self,
            checkpoint_json=checkpoint_json,
            elapsed_snapshot=elapsed_snapshot,
            telemetry_lines=telemetry_lines,
        )

    def save_checkpoint(self) -> None:
        """Persist `self.checkpoint` and active elapsed runtime atomically to `checkpoint.json`."""
        snapshot = self.snapshot_checkpoint_for_save()
        if snapshot is not None:
            self.schedule_checkpoint_flush(self._build_checkpoint_flush(snapshot))

    async def save_checkpoint_now(self) -> None:
        """Snapshot on the event loop and await a guarded off-loop flush to `checkpoint.json`."""
        snapshot = self.snapshot_checkpoint_for_save()
        if snapshot is not None:
            await self.flush_checkpoint_now(self._build_checkpoint_flush(snapshot))

    # ------------------------------------------------------------------
    # Watchdog intervention execution and attached-sidecar prompt rendering
    # ------------------------------------------------------------------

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
        lead_preemptable = self.lead_role_cls.role_name in self.watchdog_preemptable_role_names
        root_wf = self.team_root_workflow()
        for raw_target, text in steers.items():
            target = raw_target.strip().strip("\"'`").strip()
            matched_full = resolve_canonical_member_target(target, tuple(members_by_full))
            member = members_by_full.get(matched_full) if matched_full is not None else None
            if member is not None:
                full_name = member.get_full_name()
                if preempt:
                    steered_in_turn = await member.preempt_and_steer(text, sender=sender)
                    if steered_in_turn:
                        root_wf.shared_docs.append_message(
                            sender=sender,
                            scope="member",
                            audience=full_name,
                            message=text,
                        )
                        delivered.append(full_name)
                    elif self.shutting_down:
                        continue
                    elif not member.agent_runtime.closed and member.state not in (
                        AgentState.RETIRED,
                        AgentState.FAILED,
                    ):
                        root_wf.shared_docs.append_message(
                            sender=sender,
                            scope="member",
                            audience=full_name,
                            message=text,
                        )
                        delivered.append(full_name)
                        queued_for_next_turn = True
                    else:
                        # Member closed or retired mid-call without queuing; fall through to seat stash.
                        member = None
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
                if member is not None:
                    continue
            if not self.shutting_down and lead_preemptable:
                live_full_now = {
                    m.get_full_name()
                    for m in group.members_of_role(cast(type[LeadT], self.lead_role_cls))
                    if not m.agent_runtime.closed
                    and m.state not in (AgentState.RETIRED, AgentState.FAILED)
                }
                saved_by_full = {
                    f"{self.lead_workgroup_name}/{short_name}": short_name
                    for short_name in self.saved_workgroup_member_names(self.lead_workgroup_name)
                    if f"{self.lead_workgroup_name}/{short_name}" not in live_full_now
                }
                if saved_by_full:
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

    # ------------------------------------------------------------------
    # Protected subclass hooks for settlement and Watchdog interventions
    # ------------------------------------------------------------------

    async def _settle_early_stop(self) -> Literal[WorkflowState.STOPPED] | None:
        """Finalize early shutdown/stop exit before `run_lead_subflow` starts."""
        if not self.standby and (self.task.should_stop or self.operator_pause_reason is not None):
            await self.after_lead_subflow()
            return WorkflowState.STOPPED
        if not self.was_activated and self.prior_state is not None:
            return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
        return WorkflowState.STOPPED

    def _latch_lead_primary_exit(self, active_exception: BaseException | None = None) -> None:
        """Idempotently latch the `LeadCheckerPoolWorkflow` outcome before async sidecar teardown."""
        if active_exception is not None:
            self.run_settlement.latch_exception(self, active_exception)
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
            self.run_settlement.latch_outcome(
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
        self.run_settlement.latch_outcome(
            self,
            completed=True,
            report_outcome=outcome_text,
        )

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
            self.apply_watchdog_pool_mutations,
            invalidate_node_ids=invalidate_node_ids,
            demote_mature_node_ids=demote_mature_node_ids,
            reason=reason,
            active_id_attr=active_id_attr,
        )
        updated_quotas = await self.team_quotas.rebalance(
            role_quotas,
            required_role_names=(self.lead_role_cls.role_name, self.checker_role_cls.role_name),
            persist_revision=False,
        )
        if invalidated or demoted or updated_quotas:
            await self.save_checkpoint_now()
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
