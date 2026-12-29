# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `LeadCheckerCheckpoint` persistence, seat-roster reconciliation, and resumable cycle state.

Single owner of `<session>/runtime/workflow/checkpoint.json` schema and atomic I/O, historical
workgroup seat reconciliation, uninstantiated member projections, `ResumableCycleSession`, and
the `<= 2.5 KB` tail-preserving `cycle_state_card.md` formatter for `LeadCheckerPoolWorkflow`.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.config import WorkflowConfig
from forersi.sessions.location import rebase_session_internal_path
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.handoffs.briefing import (
    PendingSeatLeaseRelease,
    archive_unspawned_member_retirement,
    schedule_pending_seat_leases_release,
    utf8_clip,
)
from forersi.workflow_runtimes.handoffs.roster import reconcile_checkpoint_seat_rosters
from forersi.workflow_runtimes.monitoring.member_snapshot import SavedMemberSpec
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import write_workflow_telemetry_summary
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.state_graph import StepModelValidator
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workgroup import InboxNoticeCheckpoint

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
        LeadCheckerPoolWorkflow,
    )

CHECKERS_WORKGROUP_NAME = "checkers"
CHECKPOINT_FILENAME = "checkpoint.json"
CYCLE_STATE_CARD_FILENAME = "cycle_state_card.md"

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "CYCLE_STATE_CARD_FILENAME",
    "LeadCheckerCheckpoint",
    "ResumableCycleSession",
    "build_checkpoint_snapshot",
    "build_paused_checkpoint_members",
    "build_saved_live_member_states",
    "build_saved_workgroup_member_names",
    "build_uninstantiated_member_state_specs",
    "calibrate_scheduler_seat_counters",
    "configured_role_quota_cap",
    "flush_checkpoint_snapshot",
    "format_bounded_state_card",
    "has_active_role_quota",
    "load_pool_checkpoint",
    "reconcile_restored_workgroup_seats",
    "reset_paused_stop_checkpoint",
    "save_pool_checkpoint",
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


class ResumableCycleSession:
    """Crash-safe, steering-invalidated multi-step prompt runner for `LeadCheckerPoolWorkflow` roles.

    Flow:
        `ResumableCycleSession.start(workflow, agent, ...)`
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
            / CYCLE_STATE_CARD_FILENAME
        ).resolve()
        self.header_emitted = False

    @classmethod
    def start(
        cls,
        workflow: LeadCheckerPoolWorkflow[Any],
        agent: BaseAgent,
        *,
        revision_number: int,
        cycle_signature: list[object],
        next_review_number: int,
        path_key: str = "review_path",
    ) -> ResumableCycleSession:
        """Hydrate or initialize `pending_cycle_state` and `WatchdogReports` draft for one lead cycle.

        Called by `LeadCheckerPoolWorkflow.start_resumable_cycle`. Invalidates stale cached step
        payloads whenever `cycle_signature` diverges or `steering_revision` advances, and rebases
        saved report paths safely when a session directory was relocated.
        """
        started_steering_revision = int(workflow.checkpoint.steering_revision)
        saved_cycle: dict[str, object] = dict(workflow.checkpoint.pending_cycle_state)
        if saved_cycle.get("context_signature") != cycle_signature:
            saved_cycle = {
                "revision_number": int(revision_number),
                "context_signature": cycle_signature,
            }
            workflow.checkpoint.pending_cycle_state = dict(saved_cycle)

        saved_path = saved_cycle.get(path_key)
        saved_number = saved_cycle.get("review_number")
        if (
            isinstance(saved_path, str)
            and saved_path
            and isinstance(saved_number, int)
            and saved_number > 0
        ):
            review_number = saved_number
            reports_store = WatchdogReports(workflow.session_directory)
            rebased_candidate = Path(
                rebase_session_internal_path(
                    saved_path,
                    workflow.session_directory,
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
                workflow.persist_cycle_step(
                    saved_cycle,
                    expected_steering_revision=started_steering_revision,
                )
        else:
            reports_store = WatchdogReports(workflow.session_directory)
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
            workflow.persist_cycle_step(
                saved_cycle,
                expected_steering_revision=started_steering_revision,
            )
        return cls(
            workflow,
            agent,
            saved_cycle=saved_cycle,
            started_steering_revision=started_steering_revision,
            review_number=review_number,
            review_path=review_path,
        )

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


# ------------------------------------------------------------------
# Atomic checkpoint persistence and offline stop reset
# ------------------------------------------------------------------


def load_pool_checkpoint[CheckpointT: LeadCheckerCheckpoint](
    session_directory: Path,
    checkpoint_cls: type[CheckpointT],
) -> CheckpointT:
    """Read `checkpoint_cls` from `<session>/runtime/workflow/checkpoint.json` (or default if absent).

    Called during session validation, resume recovery, offline stop finalization, and cross-session
    inspection (`RsiDefaultWorkflow`, `SidecarWatchdogWorkflow`, and tests).
    """
    path = _pool_checkpoint_path(session_directory)
    if not path.is_file():
        return checkpoint_cls()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return checkpoint_cls.model_validate(raw)


def save_pool_checkpoint(
    session_directory: Path,
    checkpoint: BaseModel | None = None,
    *,
    serialized_json: str | None = None,
) -> None:
    """Atomically write `checkpoint` to `<session>/runtime/workflow/checkpoint.json`.

    Called by `flush_checkpoint_snapshot` and `reset_paused_stop_checkpoint`. Uses private temp-file
    replacement via `write_private_text` so interrupted writes never tear `checkpoint.json`.
    """
    if serialized_json is None:
        if checkpoint is None:
            raise ValueError(
                "save_pool_checkpoint requires either `checkpoint` or `serialized_json`."
            )
        serialized_json = (
            json.dumps(checkpoint.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
        )
    path = _pool_checkpoint_path(session_directory)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(path, serialized_json)


def reset_paused_stop_checkpoint(
    session_directory: Path,
    checkpoint_cls: type[LeadCheckerCheckpoint],
    extra_reset: Mapping[str, object],
) -> None:
    """Clear transient feedback, wake reasons, inboxes, and cycle state on offline terminal stop."""
    saved_checkpoint = load_pool_checkpoint(session_directory, checkpoint_cls)
    save_pool_checkpoint(
        session_directory,
        saved_checkpoint.model_copy(
            update={
                **extra_reset,
                "pending_feedback": None,
                "pending_wake_reasons": [],
                "pending_agent_inboxes": {},
                "pending_cycle_state": {},
            }
        ),
    )


def build_checkpoint_snapshot[CheckpointT: LeadCheckerCheckpoint](
    workflow: LeadCheckerPoolWorkflow[CheckpointT, Any, Any],
    *,
    retired_records: dict[str, list[str]],
) -> CheckpointT | None:
    """Refresh `workflow.checkpoint` in memory from live workgroup and coordinator state.

    Called on the event loop by `LeadCheckerPoolWorkflow.snapshot_checkpoint_for_save`.
    Never mutates or returns a snapshot while `workflow.standby` or `workflow.storage_abandoned`
    is latched so standby/deleted sessions cannot overwrite persisted disk state.
    """
    if workflow.standby or workflow.storage_abandoned:
        return None
    calibrate_scheduler_seat_counters(workflow)
    workgroup_members = workflow.workgroups.snapshot_member_names(
        exclude_workgroups=(workflow.config.GLOBAL_WORKGROUP_NAME,),
    )
    lead_prefix = workflow.lead_role_cls.role_name.lower()
    lead_members = [
        name
        for name in workgroup_members.get(workflow.lead_workgroup_name, ())
        if parse_member_seat_and_generation(name)[0] == lead_prefix
    ]
    next_lead_name = (
        lead_members[0]
        if lead_members
        else (
            saved_lead
            if (saved_lead := workflow.saved_lead_agent_name)
            and f"{workflow.lead_workgroup_name}/{saved_lead}" not in retired_records
            else None
        )
    )
    if workflow.has_distinct_checker_role:
        checker_prefix = workflow.checker_role_cls.role_name.lower()
        checker_members = [
            name
            for name in workgroup_members.get(workflow.checker_workgroup_name, ())
            if parse_member_seat_and_generation(name)[0] == checker_prefix
        ]
        next_checker_name = (
            checker_members[0]
            if checker_members
            else (
                saved_ck
                if (saved_ck := workflow.checkpoint.checker_name)
                and parse_member_seat_and_generation(saved_ck)[0] == checker_prefix
                and f"{workflow.checker_workgroup_name}/{saved_ck}" not in retired_records
                else None
            )
        )
    else:
        next_checker_name = None
    coordinator_role = workflow.coordinator_role_cls.role_name
    checkpoint_updates: dict[str, object] = {
        "agent_name_counters": dict(workflow.agent_scheduler.agent_name_counters),
        "coordinator_name": workflow.workgroups.global_workgroup.saved_agent_names.get(
            coordinator_role,
            workflow.checkpoint.coordinator_name,
        ),
        workflow.lead_checkpoint_field: next_lead_name,
        "checker_name": next_checker_name,
        "workgroup_members": workgroup_members,
        "pending_agent_inboxes": workflow.workgroups.snapshot_pending_inboxes(),
        "retired_records": retired_records,
        "coordinator_decision_log": list(workflow.coordinator_decision_log),
        "coordinator_open_watchpoints": list(workflow.coordinator_open_watchpoints),
    }
    workflow.checkpoint = workflow.checkpoint.model_copy(update=checkpoint_updates)
    return workflow.checkpoint.model_copy(deep=True)


def flush_checkpoint_snapshot(
    workflow: LeadCheckerPoolWorkflow[Any],
    snapshot: LeadCheckerCheckpoint | None = None,
    *,
    checkpoint_json: str | None = None,
    elapsed_snapshot: tuple[int, str] | None = None,
    telemetry_lines: Sequence[str] | None = None,
) -> None:
    """Write an immutable checkpoint snapshot and active elapsed time atomically to disk.

    Safe to call via `asyncio.to_thread` after event-loop capture. Preserves the invariant that
    `standby` and `storage_abandoned` sessions never overwrite disk checkpoints or telemetry summaries.
    """
    if workflow.standby or workflow.storage_abandoned:
        return
    if elapsed_snapshot is not None:
        elapsed_seq, elapsed_json = elapsed_snapshot
        workflow.task.write_elapsed_json(elapsed_json, seq=elapsed_seq)
    elif checkpoint_json is None:
        workflow.task.flush_elapsed()
    save_pool_checkpoint(
        workflow.session_directory,
        snapshot,
        serialized_json=checkpoint_json,
    )
    if workflow.has_owned_exploration_pool():
        lines = (
            telemetry_lines
            if telemetry_lines is not None
            else workflow.telemetry_progress_lines()
        )
        write_workflow_telemetry_summary(
            workflow.session_directory,
            lines,
            uses_experimenter="Experimenter" in workflow.agent_roles,
        )


# ------------------------------------------------------------------
# Quota-aware seat-roster reconciliation and saved-member projections
# ------------------------------------------------------------------


def configured_role_quota_cap(
    workflow: LeadCheckerPoolWorkflow[Any],
    role_cls: type[BaseAgent],
) -> int | None:
    """Return configured concurrent seat cap (`None` for unlimited, `0` when disabled) for `role_cls`."""
    if workflow.task.current_task is not None:
        raw_role = workflow.task.current_task.task_submission.agent_team.roles.get(
            role_cls.role_name
        )
        if raw_role and not any(alloc.quota != 0 for alloc in raw_role):
            return 0
        effective = workflow.team_quotas.effective_revision_roles(workflow.task.current_task)
        active_allocs = [
            alloc for alloc in effective.get(role_cls.role_name, ()) if alloc.quota != 0
        ]
        if not active_allocs:
            return 0
        if any(alloc.quota == "unlimited" for alloc in active_allocs):
            return None
        return sum(int(alloc.quota) for alloc in active_allocs)
    max_cap = workflow.agent_scheduler.max_concurrent_role(role_cls)
    return None if max_cap == "unlimited" else max(0, int(max_cap))


def has_active_role_quota(
    workflow: LeadCheckerPoolWorkflow[Any],
    role_cls: type[BaseAgent],
) -> bool:
    """Return `True` when `role_cls` currently holds at least one non-zero quota allocation."""
    if workflow.task.current_task is None:
        return False
    cap = configured_role_quota_cap(workflow, role_cls)
    return cap is None or cap > 0


def reconcile_restored_workgroup_seats(workflow: LeadCheckerPoolWorkflow[Any]) -> None:
    """Reconcile modern and legacy `checkpoint.json` workgroup seats against saved transcripts.

    Called by `LeadCheckerPoolWorkflow.restore_saved_checkpoint` before spawning agents.

    Reconciliation flow:
        checkpoint dump + (disk transcripts when legacy `workgroup_members is None`) + role caps
          --> `reconcile_checkpoint_seat_rosters`
          --> archive/remove retired seats (clearing stale lead/checker pointers)
          --> seed ordered active seats into `workgroup.saved_member_names`
          --> bind primary lead/checker pointer to the lowest active logical seat
    """
    role_workgroups = workflow.managed_role_workgroups
    role_quota_caps: dict[str, int | None] | None = None
    if workflow.task.current_task is not None and not workflow.subworkflow_reparse_task:
        role_quota_caps = {
            role_cls.role_name.lower(): configured_role_quota_cap(workflow, role_cls)
            for _, role_cls in role_workgroups
        }
    discovered = (
        discover_saved_members(workflow.session_directory)
        if workflow.checkpoint.workgroup_members is None
        else set()
    )
    active_pairs, retired_pairs = reconcile_checkpoint_seat_rosters(
        workflow.checkpoint.model_dump(mode="json"),
        discovered_pairs=discovered,
        role_quota_caps=role_quota_caps,
    )
    from forersi.agent_runtimes.account_profiles import normalize_member_base_seat

    active_base_seats = {
        normalize_member_base_seat(wg_name, ag_name)[3]
        for wg_name, ag_name in active_pairs
        if wg_name != workflow.config.GLOBAL_WORKGROUP_NAME
    }
    pending_oauth_releases: list[PendingSeatLeaseRelease] = []
    for wg_name, ag_name in retired_pairs:
        if wg_name == workflow.config.GLOBAL_WORKGROUP_NAME:
            continue
        group = workflow.workgroups.ensure(wg_name)
        if f"{wg_name}/{ag_name}" in group.retired_records:
            group.consume_saved_member_name(ag_name)
        else:
            _, _, _, retired_base_seat = normalize_member_base_seat(wg_name, ag_name)
            archive_unspawned_member_retirement(
                workflow,
                group,
                ag_name,
                release_oauth_lease=(retired_base_seat not in active_base_seats),
                pending_oauth_releases=pending_oauth_releases,
            )
        if (
            workflow.checkpoint.workgroup_members
            and wg_name in workflow.checkpoint.workgroup_members
        ):
            workflow.checkpoint.workgroup_members[wg_name] = [
                m for m in workflow.checkpoint.workgroup_members[wg_name] if m != ag_name
            ]
        if wg_name == workflow.lead_workgroup_name and workflow.saved_lead_agent_name == ag_name:
            setattr(workflow.checkpoint, workflow.lead_checkpoint_field, None)
        if (
            wg_name == workflow.checker_workgroup_name
            and workflow.checkpoint.checker_name == ag_name
        ):
            workflow.checkpoint.checker_name = None
    schedule_pending_seat_leases_release(workflow.session_directory, pending_oauth_releases)

    grouped_active: dict[str, list[str]] = {}
    for wg_name, ag_name in active_pairs:
        if wg_name != workflow.config.GLOBAL_WORKGROUP_NAME:
            grouped_active.setdefault(wg_name, []).append(ag_name)
    for wg_name, names in grouped_active.items():
        group = workflow.workgroups.ensure(wg_name)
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
        group = workflow.workgroups.workgroups_by_name.get(wg_name)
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
            if wg_name == workflow.lead_workgroup_name and role_cls is workflow.lead_role_cls:
                workflow.set_saved_lead_agent_name(first_match)
            if wg_name == workflow.checker_workgroup_name and role_cls is workflow.checker_role_cls:
                workflow.checkpoint.checker_name = first_match
        else:
            if group is not None:
                group.saved_agent_names.pop(role_cls.role_name, None)
            if wg_name == workflow.lead_workgroup_name and role_cls is workflow.lead_role_cls:
                setattr(workflow.checkpoint, workflow.lead_checkpoint_field, None)
            if wg_name == workflow.checker_workgroup_name and role_cls is workflow.checker_role_cls:
                workflow.checkpoint.checker_name = None


def calibrate_scheduler_seat_counters(workflow: LeadCheckerPoolWorkflow[Any]) -> None:
    """Align `agent_scheduler.agent_name_counters` with active/saved logical seat indices."""
    seats_by_prefix: dict[str, set[int]] = {}
    for wg_name, group in tuple(workflow.workgroups.items()):
        if wg_name == workflow.config.GLOBAL_WORKGROUP_NAME:
            if group.saved_agent_names.get(workflow.coordinator_role_cls.role_name):
                role_low = workflow.coordinator_role_cls.role_name.lower()
                workflow.agent_scheduler.agent_name_counters[role_low] = max(
                    workflow.agent_scheduler.agent_name_counters.get(role_low, 0),
                    1,
                )
            continue
        for member_name in group.active_member_names():
            prefix, seat_num, _ = parse_member_seat_and_generation(member_name)
            if prefix and seat_num >= 1:
                seats_by_prefix.setdefault(prefix, set()).add(seat_num)
    for prefix, active_seats in seats_by_prefix.items():
        workflow.agent_scheduler.agent_name_counters[prefix] = max(active_seats)


def build_saved_live_member_states(
    workflow: LeadCheckerPoolWorkflow[Any],
) -> dict[tuple[str, str], str]:
    """Return `(workgroup_name, agent_name) -> state` for all active uninstantiated members."""
    if workflow.prior_state == WorkflowState.COMPLETED and not workflow.active_event.is_set():
        return {}
    states: dict[tuple[str, str], str] = {}
    if workflow.checkpoint.coordinator_name:
        states[workflow.config.GLOBAL_WORKGROUP_NAME, workflow.checkpoint.coordinator_name] = (
            "ready"
        )
    lead_idle = workflow.lead_saved_idle_state()
    for lead_name in _effective_active_role_member_names(
        workflow,
        workflow.lead_workgroup_name,
        workflow.lead_role_cls,
        allow_attached_default=True,
    ):
        states[workflow.lead_workgroup_name, lead_name] = lead_idle
    if workflow.has_distinct_checker_role:
        for checker_name in _effective_active_role_member_names(
            workflow,
            workflow.checker_workgroup_name,
            workflow.checker_role_cls,
        ):
            states.setdefault((workflow.checker_workgroup_name, checker_name), "sleeping")
    return states


def build_saved_workgroup_member_names(
    workflow: LeadCheckerPoolWorkflow[Any],
    workgroup_name: str,
    *,
    inherited_names: Sequence[str],
) -> tuple[str, ...]:
    """Return saved or reserved lead/checker member names awaiting lazy instantiation."""
    names = list(inherited_names)
    if workgroup_name == workflow.lead_workgroup_name:
        names.extend(
            _effective_active_role_member_names(
                workflow,
                workflow.lead_workgroup_name,
                workflow.lead_role_cls,
                allow_attached_default=True,
            )
        )
        if not names and (lead_name := _default_unspawned_lead_name(workflow)):
            names.append(lead_name)
    if workgroup_name == workflow.checker_workgroup_name and workflow.has_distinct_checker_role:
        names.extend(
            _effective_active_role_member_names(
                workflow,
                workflow.checker_workgroup_name,
                workflow.checker_role_cls,
            )
        )
    return tuple(dict.fromkeys(name for name in names if name))


def build_uninstantiated_member_state_specs(
    workflow: LeadCheckerPoolWorkflow[Any],
) -> list[SavedMemberSpec]:
    """Return pure in-memory active and retired-candidate specs for saved lead/checker seats."""
    if workflow.prior_state == WorkflowState.COMPLETED and not workflow.active_event.is_set():
        return []
    specs: list[SavedMemberSpec] = []
    seen_pairs: set[tuple[str, str]] = set()
    obs_cid = getattr(workflow.checkpoint, "observing_candidate_id", None)
    lead_item_ids = (str(obs_cid),) if isinstance(obs_cid, str) and obs_cid else ()
    role_specs: list[tuple[str, type[BaseAgent], str, tuple[str, ...], bool]] = [
        (
            workflow.lead_workgroup_name,
            workflow.lead_role_cls,
            workflow.lead_saved_idle_state(),
            lead_item_ids,
            True,
        ),
    ]
    if workflow.has_distinct_checker_role:
        role_specs.append(
            (workflow.checker_workgroup_name, workflow.checker_role_cls, "sleeping", (), False)
        )

    for wg_name, role_cls, idle_state, item_ids, allow_default in role_specs:
        group = workflow.workgroups.workgroups_by_name.get(wg_name)
        active_names = _effective_active_role_member_names(
            workflow,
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
            specs.append(
                SavedMemberSpec(
                    workgroup=wg_name,
                    agent_name=member_name,
                    role_name=role_cls.role_name,
                    state=idle_state,
                    item_ids=item_ids,
                )
            )
        for saved_member in _saved_role_member_names(workflow, wg_name, role_cls):
            if saved_member in active_set or (wg_name, saved_member) in seen_pairs:
                continue
            if group is not None and saved_member in group.agents:
                continue
            if not _is_retired_member_name(workflow, wg_name, saved_member):
                seen_pairs.add((wg_name, saved_member))
                specs.append(
                    SavedMemberSpec(
                        workgroup=wg_name,
                        agent_name=saved_member,
                        role_name=role_cls.role_name,
                        state="retired",
                        require_saved_history=True,
                    )
                )
    return specs


def build_paused_checkpoint_members(
    workflow: LeadCheckerPoolWorkflow[Any],
) -> set[tuple[str, str]]:
    """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
    if workflow.prior_state == WorkflowState.COMPLETED:
        return set()
    paused: set[tuple[str, str]] = set()
    if workflow.checkpoint.coordinator_name:
        paused.add((workflow.config.GLOBAL_WORKGROUP_NAME, workflow.checkpoint.coordinator_name))
    for lead_name in _effective_active_role_member_names(
        workflow, workflow.lead_workgroup_name, workflow.lead_role_cls
    ):
        paused.add((workflow.lead_workgroup_name, lead_name))
    for checker_name in _effective_active_role_member_names(
        workflow, workflow.checker_workgroup_name, workflow.checker_role_cls
    ):
        paused.add((workflow.checker_workgroup_name, checker_name))
    return paused


# ------------------------------------------------------------------
# Bounded `<= 2.5 KB` state card formatting (tail-preserving)
# ------------------------------------------------------------------


def format_bounded_state_card(
    *,
    active_lines: Sequence[str],
    carryover_items: Sequence[str],
    max_bytes: int,
) -> str:
    """Format `## Active Cycle` and `## Carryover Open Items` within `max_bytes` without losing tail fields.

    Called by `ResumableCycleSession.write_state_card`. Reserves up to 45% of `max_bytes` for
    `## Carryover Open Items` and preserves both the head and tail active-cycle lines when middle
    lines must be elided.
    """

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


# ------------------------------------------------------------------
# Private checkpoint path and saved-member discovery helpers
# ------------------------------------------------------------------


def _pool_checkpoint_path(session_directory: Path) -> Path:
    return (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )


def _is_retired_member_name(
    workflow: LeadCheckerPoolWorkflow[Any],
    workgroup_name: str,
    agent_name: str,
) -> bool:
    full_key = f"{workgroup_name}/{agent_name}"
    if full_key in workflow.checkpoint.retired_records:
        return True
    group = workflow.workgroups.workgroups_by_name.get(workgroup_name)
    return group is not None and group.is_member_retired(agent_name)


def _saved_role_member_names(
    workflow: LeadCheckerPoolWorkflow[Any],
    workgroup_name: str,
    role_cls: type[BaseAgent],
) -> tuple[str, ...]:
    role_prefix = role_cls.role_name.lower()
    collected: list[str] = []
    group = workflow.workgroups.workgroups_by_name.get(workgroup_name)
    if group is not None:
        for member in group.members_of_role(role_cls):
            if not member.state.is_terminal and not (
                _is_retired_member_name(workflow, workgroup_name, member.agent_name)
            ):
                collected.append(member.agent_name)
        for candidate in group.saved_member_names:
            if parse_member_seat_and_generation(candidate)[0] == role_prefix and not (
                _is_retired_member_name(workflow, workgroup_name, candidate)
            ):
                collected.append(candidate)
        role_saved = group.saved_agent_names.get(role_cls.role_name)
        if role_saved and not _is_retired_member_name(workflow, workgroup_name, role_saved):
            collected.append(role_saved)

    if workflow.checkpoint.workgroup_members:
        for candidate in workflow.checkpoint.workgroup_members.get(workgroup_name, ()):
            clean_cand = str(candidate).strip()
            if (
                clean_cand
                and parse_member_seat_and_generation(clean_cand)[0] == role_prefix
                and not _is_retired_member_name(workflow, workgroup_name, clean_cand)
            ):
                collected.append(clean_cand)

    if (
        workgroup_name == workflow.lead_workgroup_name
        and role_cls is workflow.lead_role_cls
        and (saved_lead := workflow.saved_lead_agent_name)
        and not _is_retired_member_name(workflow, workgroup_name, saved_lead)
    ):
        collected.append(saved_lead)
    if (
        workgroup_name == workflow.checker_workgroup_name
        and role_cls is workflow.checker_role_cls
        and (saved_ck := workflow.checkpoint.checker_name)
        and not _is_retired_member_name(workflow, workgroup_name, saved_ck)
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


def _default_unspawned_lead_name(workflow: LeadCheckerPoolWorkflow[Any]) -> str | None:
    if not has_active_role_quota(workflow, workflow.lead_role_cls):
        return None
    saved_leads = _saved_role_member_names(
        workflow,
        workflow.lead_workgroup_name,
        workflow.lead_role_cls,
    )
    if saved_leads:
        return saved_leads[0]
    lead_group = workflow.workgroups.ensure(workflow.lead_workgroup_name)
    if lead_group.agents:
        return None
    return workflow.resolve_workgroup_seat_name(
        workflow.lead_workgroup_name,
        workflow.lead_role_cls.role_name.lower(),
        1,
        rebase_paths=True,
    )


def _effective_active_role_member_names(
    workflow: LeadCheckerPoolWorkflow[Any],
    workgroup_name: str,
    role_cls: type[BaseAgent],
    *,
    allow_attached_default: bool = False,
) -> tuple[str, ...]:
    if not has_active_role_quota(workflow, role_cls):
        return ()
    saved = _saved_role_member_names(workflow, workgroup_name, role_cls)
    if saved:
        cap = configured_role_quota_cap(workflow, role_cls)
        return saved[:cap] if (cap is not None and cap >= 0) else saved
    if (
        allow_attached_default
        and (
            workflow.enclosing_parent_workflow is not None
            or (workflow.task.current_task is not None and not workflow.standby)
        )
        and (default_lead := _default_unspawned_lead_name(workflow))
    ):
        return (default_lead,)
    return ()
