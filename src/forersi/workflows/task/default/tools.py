# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents (`CoordinatorAgent`, `ExplorerAgent`, `ExperimenterAgent`) and 6-step MCP tools."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage.transcript_heritage import resolve_logical_seat_identity
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import prune_covered_directories
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.coordinator_agent import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    build_default_healthy_role_skeleton,
    commit_coordinator_task_submission,
    record_operator_intent,
    resolve_coordinator_task_submission,
)
from forersi.workflow_runtimes.evaluation.report import (
    ExperimentResultRecord,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    SETTLED_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationNameInput,
    ExplorationSubmission,
    is_multi_parent_synthesis,
    normalize_external_ref_entry,
    record_markdown,
    summarize_synthesis_cadence,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.exploration_pool.task import ReferenceBenchmark
from forersi.workflow_runtimes.exploration_pool.task_state import (
    DEFAULT_WORK_CHECKIN_INTERVAL_SECONDS,
    ReferenceLandmark,
    read_reference_landmarks,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.knowledge.shared_docs import probe_network_reachability
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint
from forersi.workflow_runtimes.workspaces.reclamation import (
    ensure_pool_item_workspace_git_metadata,
    provision_workspace_from_parent,
    reclaim_retired_workspaces,
)

from .checkpoint import EXPLORERS_WORKGROUP_NAME, EvaluationMode
from .state_machine import (
    ExplorerSlot,
    ExplorerStep,
    PendingCheckSubmission,
    compute_smoothed_work_checkin_threshold,
)

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "CoordinatorAgent",
    "DiscoveredReferenceLandmark",
    "ExperimenterAgent",
    "ExplorerAgent",
    "ParentExplorationNote",
    "ReferenceLandmarkKind",
    "persist_discovered_reference_landmarks",
]

DOMAIN_TOOL_ERRORS = (ValidationError, ValueError, OSError)
_SINGLE_ANCHOR_BRANCH_GUIDANCE = (
    "Branch from a single settled anchor (a mature branch, an earlier branch, or `#0`) "
    "and submit a fresh-mechanism exploration instead."
)

type ReferenceLandmarkKind = Literal[
    "oss_floor",
    "official_reference",
    "leaderboard_target",
    "theoretical_bound",
]


class ParentExplorationNote(BaseModel):
    """Structured per-parent attribution note avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    parent_id: SingleLineText = Field(description="Parent exploration ID (e.g. `'0'` or `'#2'`).")
    note: RequiredText = Field(
        description="Concrete contribution or delta relative to `parent_id`."
    )


class DiscoveredReferenceLandmark(ReferenceBenchmark):
    """Calibrated external reference anchor persisted to `<session>/reference_landmarks.json`."""

    model_config = ConfigDict(extra="forbid")
    condition: str = Field(
        default="default",
        description="Evaluation condition matching `#0` (`ExperimentMetricResult.condition`).",
    )


def _normalize_external_refs(external_refs: Sequence[str] | None) -> list[str]:
    """Deduplicate and normalize `external_refs` with lightweight relative `cache/...` paths."""
    return list(
        dict.fromkeys(
            norm for raw in (external_refs or ()) if (norm := normalize_external_ref_entry(raw))
        )
    )


class CoordinatorAgent(BaseCoordinatorAgent):
    """Task-requirements author and zero-blocking read-only `GlobalSituationSnapshot` interface."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.request_exploration_direction,
                self.relay_experiment_result,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        flush_knowledge_curation: bool = False,
        knowledge_scout_focus: str | None = None,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Publish or revise the task declaration via `task_submission` or `submission_file`."""
        resolved_submission = resolve_coordinator_task_submission(
            task_submission,
            submission_file,
            session_directory=workflow.session_directory,
        )
        roles = dict(resolved_submission.agent_team.roles)
        if CoordinatorAgent.role_name in roles:
            raise ToolError(
                "Omit `Coordinator` from `agent_team.roles` (Coordinator uses the entry `--harness`/`--model`)."
            )
        if not roles:
            unit_count = len(resolved_submission.constraints.resources.experiment_resources.units)
            default_quotas: list[tuple[str, int]] = [
                ("Explorer", max(1, unit_count)),
                ("Experimenter", max(1, unit_count)),
                ("Checker", 1),
                ("Watchdog", 1),
            ]
            roles = build_default_healthy_role_skeleton(
                workflow,
                role_quotas=default_quotas,
            )
            resolved_submission = resolved_submission.model_copy(
                update={
                    "agent_team": resolved_submission.agent_team.model_copy(update={"roles": roles})
                }
            )
        allowed = {*workflow.agent_roles, *workflow.companion_role_names} - {
            CoordinatorAgent.role_name
        }
        unknown = sorted(set(roles) - allowed)
        if unknown:
            raise ToolError(f"Unknown role(s) {unknown}; allowed roles: {sorted(allowed)}.")
        effective_roles = workflow.effective_team_roles(roles)
        for req_role in workflow.required_team_role_names:
            if not any(a.quota != 0 for a in effective_roles.get(req_role, ())):
                raise ToolError(f"`agent_team.roles.{req_role}` must allocate quota >= 1.")

        previous, revision = await commit_coordinator_task_submission(
            workflow,
            resolved_submission,
            effective_roles,
        )
        await workflow.activate_from_coordinator()
        if previous is not None:
            await workflow.on_coordinator_task_revised(previous, revision)
        return {
            "revision_number": revision.revision_number,
            "operator_intent_path": str(workflow.operator_intent_path),
            **workflow.apply_coordinator_knowledge_curation_directive(
                reason=f"coordinator_revision_{revision.revision_number}",
                flush_knowledge_curation=flush_knowledge_curation,
                knowledge_scout_focus=knowledge_scout_focus,
            ),
        }

    async def request_exploration_direction(
        self,
        direction: str,
        suggested_parallel_explorers: int | None = None,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Queue an explicit user/Coordinator strategic direction for autonomous Explorer pickup."""
        cleaned = direction.strip()
        if not cleaned:
            raise ToolError("`direction` must be non-empty.")
        already_claimed = any(
            not workflow.explorers.slot_has_committed_direction(s)
            and s.suggested_direction == cleaned
            for s in workflow.explorers.slots
        )
        if not already_claimed and cleaned not in workflow.checkpoint.requested_directions:
            workflow.checkpoint.requested_directions.append(cleaned)
        if suggested_parallel_explorers is not None and suggested_parallel_explorers >= 1:
            workflow.checkpoint.suggested_orthogonal_tracks = int(suggested_parallel_explorers)
        record_operator_intent(
            workflow.session_directory,
            source="User direction request (`Coordinator`)",
            note=cleaned,
        )
        relayed = workflow.notify_operator_direction_queued(
            f"New direction recorded in `{workflow.operator_intent_path}`: {cleaned}",
            sender=self.get_full_name(),
        )
        return {
            "queued_direction": cleaned,
            "pending_count": len(workflow.checkpoint.requested_directions),
            "relayed_to": relayed,
        }

    async def relay_experiment_result(
        self,
        result: ExperimentResultRecord,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Relay an externally executed `ExperimentResultRecord` when `Experimenter` is omitted."""
        try:
            return await asyncio.to_thread(
                workflow.experiments.record_result,
                result,
                experimenter_name="coordinator",
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error


class ExplorerAgent(BaseAgent):
    """Stateful research and engineering worker driven by the 6-step `EXPLORER_STATE_GRAPH`."""

    role_name = "Explorer"
    enables_knowledge_search = True

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.bound_slot: ExplorerSlot | None = None
        self.step_next_state: ExplorerStep | None = None
        self._step_exit_in_flight: str | None = None

        tools = [
            register_agent_tool(self.complete_study),
            register_agent_tool(self.enter_study),
            register_agent_tool(self.enter_reflect),
            register_agent_tool(self.complete_reflection),
            register_agent_tool(self.set_parents),
            register_agent_tool(self.submit_exploration_item),
            register_agent_tool(self.submit_experiment),
            register_agent_tool(self.submit_for_check),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def _resolve_work_checkin_context(
        self,
        *,
        step: str,
    ) -> tuple[ExplorerSlot, ExplorationItem, tuple[str, int], float, float | None, int] | None:
        """Return `(slot, item, stretch_key, threshold_s, empirical_avg_s, sample_count)` when eligible."""
        if step != str(ExplorerStep.WORK):
            return None
        slot = self.bound_slot
        if slot is None or not slot.active_item_id or slot.active_item_id == BASELINE_ID:
            return None
        eid = slot.active_item_id
        try:
            item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError:
            return None
        if not item.direction_committed:
            return None
        stretch_key = (eid, len(item.experiment_results))
        if slot.work_checkin_sent_key == stretch_key:
            return None
        rev = self.workflow.task.current_task
        initial_seconds = (
            rev.task_submission.constraints.work_checkin_interval_seconds
            if rev is not None
            else DEFAULT_WORK_CHECKIN_INTERVAL_SECONDS
        )
        if initial_seconds <= 0:
            return None
        threshold, empirical, sample_count = compute_smoothed_work_checkin_threshold(
            self.workflow.exploration_pool.list(),
            initial_seconds=float(initial_seconds),
        )
        if threshold <= 0.0:
            return None
        return slot, item, stretch_key, threshold, empirical, sample_count

    def resolve_soft_checkin_delay_seconds(self, *, step: str) -> float | None:
        """Schedule one non-preemptive self-check once the current `WORK` stretch reaches the smoothed session pace."""
        resolved = self._resolve_work_checkin_context(step=step)
        if resolved is None:
            return None
        slot, _, stretch_key, threshold, _, _ = resolved
        if slot.work_stretch_key != stretch_key or slot.work_stretch_started_at is None:
            slot.work_stretch_key = stretch_key
            slot.work_stretch_started_at = time.monotonic()
        already_spent = max(0.0, time.monotonic() - slot.work_stretch_started_at)
        return max(1.0, threshold - already_spent)

    def build_soft_checkin_message(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        delay_seconds: float,
    ) -> str | None:
        """Build a one-shot neutral, two-sided `WORK` self-check steer and latch it for this stretch."""
        _ = delay_seconds
        resolved = self._resolve_work_checkin_context(step=step)
        if resolved is None:
            return None
        slot, item, stretch_key, threshold, empirical, sample_count = resolved
        slot.work_checkin_sent_key = stretch_key
        stretch_elapsed = max(
            elapsed_seconds,
            time.monotonic() - (slot.work_stretch_started_at or time.monotonic()),
        )
        elapsed_min = max(1, round(stretch_elapsed / 60.0))
        if empirical is not None and sample_count >= 1:
            pace_anchor = (
                f"session settled `WORK` average ~{max(1, round(empirical / 60.0))}m "
                f"across {sample_count} node(s)"
            )
        else:
            pace_anchor = f"initial {max(1, round(threshold / 60.0))}m self-check pace"
        eval_context = (
            "with no formal evaluation submitted yet"
            if len(item.experiment_results) == 0
            else "since the last returned evaluation"
        )
        return (
            f"Quick neutral check-in: you have spent ~{elapsed_min}m in `WORK` on `#{item.exploration_id}` "
            f"{eval_context} ({pace_anchor}). "
            "If you are advancing solid model training, a deep derivation, or a complex build whose "
            "local probes show steady progress, stay focused and finish cleanly rather than rushing a "
            "half-baked submission. "
            "If instead you are spinning in uncalibrated local search, hand-rebuilding infrastructure "
            "that an allowed mature library or a clean settled parent already covers, or wrestling with "
            "a cracked premise, queue a minimal testable slice to `Experimenter` or pivot promptly."
        )

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Surface active slot step, node checkout, record, and artifacts on Turn-1 rotation."""
        slot = self.bound_slot
        if slot is None:
            return ()
        lines = [
            f"- Slot #{slot.slot_index}: step=`{slot.state}`, active_item=`{slot.active_item_id or 'none'}`"
        ]
        if slot.active_item_id:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(slot.active_item_id)
                item_dir = self.workflow.exploration_pool.item_directory(slot.active_item_id)
                lines.append(
                    f"- Active node `#{slot.active_item_id}` (`{item.name}`, status=`{item.status}`, "
                    f"parents={list(item.parent_exploration_ids)}): workspace=`{item.code_workspace_path}`, "
                    f"record=`{item_dir / item.exploration_record_path}`, artifacts=`{item_dir / 'artifacts'}`"
                )
        if slot.feedback:
            lines.append(f"- Step feedback: {slot.feedback}")
        return tuple(lines)

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose the active node ID bound to this Explorer for usage attribution."""
        if self.bound_slot is not None and self.bound_slot.active_item_id:
            return (self.bound_slot.active_item_id,)
        return ()

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while waiting at zero tokens on `Experimenter` or blind `Checker`."""
        return self.bound_slot is not None and self.bound_slot.is_waiting_externally_at(
            self.step_next_state
        )

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
        """Wake `ExplorerPoolDriver` when a direct peer or oversight message arrives."""
        _ = sender
        self.workflow.explorers.wake_all()

    @asynccontextmanager
    async def _claim_step_exit(self, tool_name: str) -> AsyncGenerator[None]:
        """Reject concurrent or re-entrant step-exit tool calls within the same turn."""
        self.require_tool_submission(tool_name)
        if self.step_next_state is not None or self._step_exit_in_flight is not None:
            active = self._step_exit_in_flight or str(self.step_next_state)
            raise ToolError(
                f"Another step exit ({active}) is already claimed in this turn; "
                f"do not call `{tool_name}` concurrently or after an exit tool succeeded."
            )
        self._step_exit_in_flight = tool_name
        try:
            yield
        finally:
            if self._step_exit_in_flight == tool_name:
                self._step_exit_in_flight = None

    # ------------------------------------------------------------------
    # Step 1: STUDY (lock-free, carries any active workspace)
    # ------------------------------------------------------------------

    async def complete_study(
        self,
        summary: str,
        next_step: Literal["select_direction", "work", "study"] | None = None,
        primary_sources: list[str] | None = None,
        discovered_landmarks: list[DiscoveredReferenceLandmark] | None = None,
        superseded_landmark_labels: list[str] | None = None,
        orthogonal_parallel_tracks: int | None = None,
        *,
        no_external_benchmarks: bool = False,
    ) -> dict[str, object]:
        """Complete or continue a lock-free `STUDY` turn and transition to `SELECT_DIRECTION`, `WORK`, or `STUDY`."""
        async with self._claim_step_exit("complete_study"):
            slot = self.bound_slot
            assert slot is not None
            cleaned_summary = summary.strip()
            if not cleaned_summary:
                raise ToolError(
                    "Record the firsthand sources inspected and concrete mechanism insights in `summary`."
                )
            if discovered_landmarks and no_external_benchmarks:
                raise ToolError(
                    "Pass either `discovered_landmarks=[...]` or `no_external_benchmarks=True`, not both."
                )
            has_committed = self.workflow.explorers.slot_has_committed_direction(slot)
            resolved_next = next_step or ("work" if has_committed else "select_direction")
            if has_committed and resolved_next == "select_direction":
                raise ToolError(
                    f"Active node `#{slot.active_item_id}` already committed its direction; return to `next_step='work'` "
                    "(and call `submit_for_check` if retiring or settling this branch)."
                )
            if not has_committed and resolved_next == "work":
                raise ToolError(
                    "No committed direction is open yet; use `next_step='select_direction'` and call `submit_exploration_item` first."
                )

            if not self.workflow.checkpoint.network_reachability:
                self.workflow.checkpoint.network_reachability = await asyncio.to_thread(
                    probe_network_reachability
                )
            landmarks_count: int | None = None
            if (
                discovered_landmarks is not None
                or superseded_landmark_labels
                or no_external_benchmarks
            ):
                seed_landmarks = discovered_landmarks if discovered_landmarks is not None else ()
                _, landmarks_count = persist_discovered_reference_landmarks(
                    self.workflow.session_directory,
                    seed_landmarks,
                    superseded_landmark_labels,
                    no_external_benchmarks=no_external_benchmarks,
                )
                self.workflow.request_report_refresh()

            self.workflow.checkpoint.study_rounds += 1
            if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
                self.workflow.checkpoint.suggested_orthogonal_tracks = int(
                    orthogonal_parallel_tracks
                )

            clean_sources = _normalize_external_refs(primary_sources)

            slot.feedback = None
            self.step_next_state = ExplorerStep(resolved_next)
            self.workflow.save_checkpoint()
            if resolved_next != "study":
                self.workflow.notify_knowledge_curation_progress()
                self.workflow.explorers.wake_all()
            out: dict[str, object] = {
                "study_rounds": self.workflow.checkpoint.study_rounds,
                "next_step": resolved_next,
                "primary_sources": clean_sources,
                "summary": cleaned_summary,
            }
            if landmarks_count is not None:
                out["reference_landmarks_path"] = str(self.workflow.reference_landmarks_path)
                out["landmarks_recorded"] = landmarks_count
            return out

    async def enter_study(self, focus: str) -> dict[str, object]:
        """Enter lock-free `STUDY` from `SELECT_DIRECTION` or `WORK` (carrying any active workspace)."""
        async with self._claim_step_exit("enter_study"):
            cleaned = focus.strip()
            if not cleaned:
                raise ToolError(
                    "State what primary papers, source code, or bottleneck gap to study in `focus`."
                )
            if self.bound_slot is not None:
                self.bound_slot.feedback = cleaned
            self.step_next_state = ExplorerStep.STUDY
            return {
                "next_step": str(ExplorerStep.STUDY),
                "active_item_id": self.bound_slot.active_item_id if self.bound_slot else None,
                "focus": cleaned,
            }

    async def enter_reflect(self, focus: str) -> dict[str, object]:
        """Enter lock-free `REFLECT` on demand from `SELECT_DIRECTION` or `WORK`."""
        async with self._claim_step_exit("enter_reflect"):
            cleaned = focus.strip()
            if not cleaned:
                raise ToolError(
                    "State concisely what expectation gap, surprise, or assumption to reflect on in `focus`."
                )
            if self.bound_slot is not None:
                self.bound_slot.feedback = cleaned
            self.step_next_state = ExplorerStep.REFLECT
            return {
                "next_step": str(ExplorerStep.REFLECT),
                "active_item_id": self.bound_slot.active_item_id if self.bound_slot else None,
                "focus": cleaned,
            }

    async def complete_reflection(
        self,
        summary: str,
        next_step: Literal["select_direction", "work", "study"],
    ) -> dict[str, object]:
        """Conclude a lock-free `REFLECT` turn and carry the updated takeaway into the next step."""
        async with self._claim_step_exit("complete_reflection"):
            slot = self.bound_slot
            assert slot is not None
            cleaned_summary = summary.strip()
            if not cleaned_summary:
                raise ToolError(
                    "Provide a concise plain-language reflection `summary` (what changed in your understanding and what you will do differently next)."
                )
            has_committed = self.workflow.explorers.slot_has_committed_direction(slot)
            if next_step == "work" and not has_committed:
                raise ToolError(
                    "No committed exploration branch is open yet; pass `next_step='select_direction'` or `'study'`."
                )
            if next_step == "select_direction" and has_committed:
                raise ToolError(
                    f"Active branch `#{slot.active_item_id}` already committed its direction; return to `'work'` (to revise or call `submit_for_check`) or `'study'`."
                )
            slot.feedback = f"Reflection takeaway: {cleaned_summary}"
            self.step_next_state = ExplorerStep(next_step)
            self.workflow.save_checkpoint()
            return {
                "next_step": next_step,
                "active_item_id": slot.active_item_id,
                "summary": cleaned_summary,
            }

    # ------------------------------------------------------------------
    # Step 2: SELECT_DIRECTION (metadata-only `set_parents` + direction commit)
    # ------------------------------------------------------------------

    async def set_parents(
        self,
        parent_exploration_ids: list[str],
        name: ExplorationNameInput | None = None,
        description: str | None = None,
        expected_outcome: str | None = None,
    ) -> dict[str, object]:
        """Update parent metadata (and optional `name`, `description`, `expected_outcome`) atomically without copying files."""
        slot = self.bound_slot
        if slot is None or slot.active_item_id is None:
            raise ToolError("No active exploration node is bound to this slot yet.")
        eid = slot.active_item_id
        try:
            item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError as error:
            raise ToolError(str(error)) from error
        if item.status in SETTLED_EXPLORATION_STATUSES or item.status == "pending_confirmation":
            raise ToolError(
                f"Parents of `#{eid}` cannot be updated while `status={item.status!r}`."
            )
        if eid == BASELINE_ID and parent_exploration_ids:
            raise ToolError("Baseline `#0` has no parents; pass `parent_exploration_ids=[]`.")

        cleaned_raw = [
            cleaned
            for raw in parent_exploration_ids
            if isinstance(raw, str) and (cleaned := raw.strip().lstrip("#"))
        ]
        if eid in cleaned_raw:
            raise ToolError(f"Exploration `#{eid}` cannot list itself as a parent.")

        if not parent_exploration_ids:
            parents: list[str] = []
            chosen_primary: str | None = None
        else:
            try:
                parents, chosen_primary = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
            if eid in parents:
                raise ToolError(f"Exploration `#{eid}` cannot list itself as a parent.")

        old_parents = {
            p.strip().lstrip("#") for p in item.parent_exploration_ids if p and p.strip()
        }
        new_parents = set(parents)
        is_disjoint_pivot = (old_parents != new_parents) and not (old_parents & new_parents)
        if (
            item.direction_committed
            and is_disjoint_pivot
            and (name is None or description is None or expected_outcome is None)
        ):
            raise ToolError(
                f"Pivoting committed node `#{eid}` from parents {sorted(old_parents)} to "
                f"disjoint parents {parents} requires passing updated `name`, `description`, "
                "and `expected_outcome` so `exploration_map.md` and SQLite never retain stale "
                "lineage titles or cross-topic expectations."
            )

        updates: dict[str, Any] = {
            "parent_exploration_ids": parents,
        }
        if item.provisioned_from_parent_id is None:
            updates["provisioned_from_parent_id"] = chosen_primary
        if name is not None:
            clean_name = name.strip()
            if not clean_name:
                raise ToolError("`name` must be non-empty when provided to `set_parents`.")
            updates["name"] = clean_name
        if description is not None:
            clean_description = description.strip()
            if not clean_description:
                raise ToolError("`description` must be non-empty when provided to `set_parents`.")
            updates["description"] = clean_description
        if expected_outcome is not None:
            clean_expected = expected_outcome.strip()
            if not clean_expected:
                raise ToolError(
                    "`expected_outcome` must be non-empty when provided to `set_parents`."
                )
            updates["expected_outcome"] = clean_expected

        if parents:
            pool_items_now = self.workflow.exploration_pool.list()
            items_by_id = {
                item_id: existing
                for existing in pool_items_now
                if (item_id := (existing.exploration_id or "").strip())
            }
            was_merge = is_multi_parent_synthesis(item.parent_exploration_ids, items_by_id)
            if is_multi_parent_synthesis(parents, items_by_id) and (
                not was_merge or set(parents) != set(item.parent_exploration_ids)
            ):
                self._enforce_synthesis_cadence_guard(
                    parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    exclude_exploration_id=eid,
                    check_cadence_limits=not was_merge,
                )
        try:
            updated = self.workflow.exploration_pool.update(eid, updates)
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        return {
            "exploration_id": eid,
            "name": updated.name,
            "description": updated.description,
            "expected_outcome": updated.expected_outcome,
            "parent_exploration_ids": list(updated.parent_exploration_ids),
            "provisioned_from_parent_id": updated.provisioned_from_parent_id,
            "code_workspace_path": updated.code_workspace_path,
            "metadata_only": True,
            "note": (
                "Metadata updated only; workspace files were not modified. Re-run "
                "`submit_experiment` after updating workspace code."
            ),
        }

    async def submit_exploration_item(
        self,
        name: ExplorationNameInput,
        description: str,
        parent_exploration_ids: list[str] | None = None,
        expected_outcome: str = "",
        code_workspace_path: str | None = None,
        required_units: int = 1,
        expected_duration_seconds: int | None = None,
        target_metrics: list[MetricTarget] | None = None,
        primary_parent_id: str | None = None,
        orthogonal_parallel_tracks: int | None = None,
        external_refs: list[str] | None = None,
        knowledge_refs: list[str] | None = None,
        experiment_spec: str | None = None,
        supersede_queued_ids: list[str] | None = None,
        queue_experiment: bool = False,
    ) -> dict[str, object]:
        """Commit direction on `#N` (`selecting` -> `exploring`) and enter `WORK`.

        Anchor `expected_outcome` in the measurable bottleneck error or cost headroom observed in
        preliminary probes (plus the primary condition that could make the change neutral or worse)
        rather than ungrounded headline wishes.
        """
        async with self._claim_step_exit("submit_exploration_item"):
            return await self._execute_submit_exploration_item(
                name=name,
                description=description,
                parent_exploration_ids=parent_exploration_ids,
                expected_outcome=expected_outcome,
                code_workspace_path=code_workspace_path,
                required_units=required_units,
                expected_duration_seconds=expected_duration_seconds,
                target_metrics=target_metrics,
                primary_parent_id=primary_parent_id,
                orthogonal_parallel_tracks=orthogonal_parallel_tracks,
                external_refs=external_refs,
                knowledge_refs=knowledge_refs,
                experiment_spec=experiment_spec,
                supersede_queued_ids=supersede_queued_ids,
                queue_experiment=queue_experiment,
            )

    async def _execute_submit_exploration_item(
        self,
        *,
        name: ExplorationNameInput,
        description: str,
        parent_exploration_ids: list[str] | None,
        expected_outcome: str,
        code_workspace_path: str | None,
        required_units: int,
        expected_duration_seconds: int | None,
        target_metrics: list[MetricTarget] | None,
        primary_parent_id: str | None,
        orthogonal_parallel_tracks: int | None,
        external_refs: list[str] | None,
        knowledge_refs: list[str] | None,
        experiment_spec: str | None,
        supersede_queued_ids: list[str] | None,
        queue_experiment: bool,
    ) -> dict[str, object]:
        slot = self.bound_slot
        assert slot is not None
        existing_eid = slot.active_item_id
        existing_item: ExplorationItem | None = None
        if existing_eid is not None:
            with suppress(FileNotFoundError):
                existing_item = self.workflow.exploration_pool.get(existing_eid)
            if existing_item is not None and existing_item.direction_committed:
                raise ToolError(
                    f"Node `#{existing_eid}` has already committed its direction; continue in `WORK`."
                )

        is_baseline = (existing_eid == BASELINE_ID) or (not self.workflow.has_baseline_item())
        chosen_parent: str | None = None
        try:
            if is_baseline:
                parents: list[str] = []
            elif parent_exploration_ids is not None and len(parent_exploration_ids) == 0:
                parents = []
            elif (
                parent_exploration_ids is None
                and existing_item is not None
                and existing_item.parent_exploration_ids
            ):
                parents, chosen_parent = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    existing_item.parent_exploration_ids,
                    primary_parent_id=primary_parent_id,
                )
            else:
                parents, chosen_parent = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids or [BASELINE_ID],
                    primary_parent_id=primary_parent_id,
                )
            if existing_eid is not None and existing_eid in parents:
                raise ValueError(f"Exploration `#{existing_eid}` cannot list itself as a parent.")

            spec_md = (
                experiment_spec.strip() if (experiment_spec and experiment_spec.strip()) else None
            )
            effective_spec = (
                spec_md
                if spec_md is not None
                else (existing_item.experiment_spec if existing_item else None)
            )
            sub = ExplorationSubmission(
                name=name.strip(),
                description=description.strip(),
                expected_outcome=expected_outcome.strip(),
                parent_exploration_ids=parents,
                code_workspace_path=code_workspace_path,
                experiment_spec=effective_spec,
                required_units=max(1, int(required_units)),
                expected_duration_seconds=(
                    int(expected_duration_seconds)
                    if (
                        expected_duration_seconds is not None and int(expected_duration_seconds) > 0
                    )
                    else None
                ),
                target_metrics=target_metrics or [],
                external_refs=_normalize_external_refs(external_refs),
                knowledge_refs=[
                    " ".join(r.split()) for r in (knowledge_refs or []) if str(r).strip()
                ],
            )
            if queue_experiment and not ((sub.experiment_spec or "").strip() or sub.target_metrics):
                raise ValueError(
                    "`queue_experiment=True` requires a non-empty `experiment_spec` or `target_metrics`."
                )
            preview_item = ExplorationItem(
                **sub.model_dump(),
                status="exploring",
                direction_committed=True,
            )
            if not is_baseline:
                self.workflow.validate_direction_submission(sub, record_markdown(preview_item))
            if queue_experiment and self.workflow.has_team_experimenter():
                self.workflow.validate_exploration_submission(
                    preview_item,
                    record_markdown=record_markdown(preview_item),
                    experiment_spec=sub.experiment_spec,
                    evaluation_mode="full",
                )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error

        validated_supersede_ids: tuple[str, ...] = ()
        if not is_baseline and parents:
            pool_items_now = self.workflow.exploration_pool.list()
            items_by_id = {
                item_id: existing
                for existing in pool_items_now
                if (item_id := (existing.exploration_id or "").strip())
            }
            if supersede_queued_ids:
                validated_supersede_ids = self._validate_direction_supersede_ids(
                    supersede_queued_ids,
                    candidate_parents=parents,
                    items_by_id=items_by_id,
                )
            if is_multi_parent_synthesis(parents, items_by_id):
                self._enforce_synthesis_cadence_guard(
                    parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    superseded_queued_ids=validated_supersede_ids,
                    exclude_exploration_id=existing_eid,
                )

        rev = self.workflow.task.current_task
        rev_num = rev.revision_number if rev is not None else 1

        explicit_ws = (
            Path(code_workspace_path).expanduser().resolve()
            if (code_workspace_path and Path(code_workspace_path).expanduser().is_dir())
            else None
        )

        if existing_eid is not None and existing_item is not None:
            eid = existing_eid
            if is_baseline and explicit_ws is not None:
                target_ws = explicit_ws
            elif existing_item.code_workspace_path:
                target_ws = Path(existing_item.code_workspace_path).expanduser().resolve()
                target_ws.mkdir(mode=0o755, parents=True, exist_ok=True)
            else:
                target_ws = (self.workflow.workspaces_directory / str(eid)).resolve()
                target_ws.mkdir(mode=0o755, parents=True, exist_ok=True)

            merged_ext_refs = list(
                dict.fromkeys([*existing_item.external_refs, *sub.external_refs])
            )
            merged_kb_refs = list(
                dict.fromkeys([*existing_item.knowledge_refs, *sub.knowledge_refs])
            )
            self.workflow.exploration_pool.update(
                eid,
                name=sub.name,
                description=sub.description,
                expected_outcome=sub.expected_outcome,
                parent_exploration_ids=parents,
                provisioned_from_parent_id=chosen_parent,
                experiment_spec=sub.experiment_spec,
                required_units=sub.required_units,
                expected_duration_seconds=sub.expected_duration_seconds,
                target_metrics=sub.target_metrics,
                external_refs=merged_ext_refs,
                knowledge_refs=merged_kb_refs,
                code_workspace_path=str(target_ws),
                status="exploring",
                direction_committed=True,
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=self.agent_runtime.agent_config.model,
                workflow_source=self.workflow.active_workflow_source(),
            )
        else:
            # Hot-reload fallback when an older session entered `SELECT_DIRECTION` without auto-allocation.
            eid = self.workflow.exploration_pool.add(
                ExplorationItem(
                    exploration_id=BASELINE_ID if is_baseline else None,
                    name=sub.name,
                    description=sub.description,
                    expected_outcome=sub.expected_outcome,
                    parent_exploration_ids=parents,
                    provisioned_from_parent_id=chosen_parent,
                    experiment_spec=sub.experiment_spec,
                    required_units=sub.required_units,
                    expected_duration_seconds=sub.expected_duration_seconds,
                    target_metrics=sub.target_metrics,
                    external_refs=sub.external_refs,
                    knowledge_refs=sub.knowledge_refs,
                    status="exploring",
                    direction_committed=True,
                    workgroup_name=self.workgroup.workgroup_name,
                    explorer_name=self.agent_name,
                    explorer_model=self.agent_runtime.agent_config.model,
                    workflow_source=self.workflow.active_workflow_source(),
                ),
                task_revision_number=rev_num,
            )
            if is_baseline and explicit_ws is not None:
                target_ws = explicit_ws
            else:
                target_ws = (self.workflow.workspaces_directory / str(eid)).resolve()
                target_ws.mkdir(mode=0o755, parents=True, exist_ok=True)
            self.workflow.exploration_pool.update(eid, code_workspace_path=str(target_ws))

        restored_reclaimed_parent = False
        if not is_baseline and chosen_parent is not None:
            primary_parent_id_resolved = chosen_parent

            def _maybe_restore_reclaimed_parent() -> bool:
                if target_ws.is_dir() and any(target_ws.iterdir()):
                    return False
                try:
                    parent_item = self.workflow.exploration_pool.get(primary_parent_id_resolved)
                except FileNotFoundError:
                    return False
                parent_ws = parent_item.code_workspace_path
                if parent_ws and Path(parent_ws).is_dir():
                    return False
                restored = provision_workspace_from_parent(
                    self.workflow.exploration_pool,
                    primary_parent_id_resolved,
                    target_ws,
                    overwrite_non_empty=False,
                )
                target_ws.mkdir(mode=0o755, parents=True, exist_ok=True)
                return restored

            restored_reclaimed_parent = await asyncio.to_thread(_maybe_restore_reclaimed_parent)

        if validated_supersede_ids:
            await self._retire_superseded_queued_items(
                validated_supersede_ids, superseded_by_id=eid
            )
        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = max(
                self.workflow.checkpoint.suggested_orthogonal_tracks,
                int(orthogonal_parallel_tracks),
            )
        slot.active_item_id = eid
        consumed_direction = False
        if (
            slot.suggested_direction
            and slot.suggested_direction in self.workflow.checkpoint.requested_directions
        ):
            self.workflow.checkpoint.requested_directions.remove(slot.suggested_direction)
            consumed_direction = True
        slot.suggested_direction = None
        slot.feedback = None
        if queue_experiment and self.workflow.has_team_experimenter():
            committed_item = self.workflow.exploration_pool.get(eid)
            queue_updates: dict[str, Any] = {}
            _, matches_verified = await self._prepare_experiment_queue_updates(
                committed_item,
                queue_updates,
                spec_md=committed_item.experiment_spec,
                evaluation_mode="full",
            )
            self._enqueue_prepared_experiment(
                eid,
                item=committed_item,
                updates=queue_updates,
                matches_verified=matches_verified,
                evaluation_mode="full",
                return_step=ExplorerStep.WORK,
            )
            if consumed_direction:
                self.workflow.save_checkpoint()
            self.workflow.explorers.wake_all()
            out_queued: dict[str, object] = {
                "exploration_id": eid,
                "provisioned_from_parent_id": chosen_parent,
                "code_workspace_path": str(target_ws),
                "queued_for_experiment": True,
                "next_step": str(ExplorerStep.AWAIT_EXPERIMENT),
            }
            if restored_reclaimed_parent:
                out_queued["restored_reclaimed_parent_workspace"] = True
            return out_queued
        self.step_next_state = ExplorerStep.WORK
        if consumed_direction:
            self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        out_work: dict[str, object] = {
            "exploration_id": eid,
            "provisioned_from_parent_id": chosen_parent,
            "code_workspace_path": str(target_ws),
            "next_step": str(ExplorerStep.WORK),
        }
        if restored_reclaimed_parent:
            out_work["restored_reclaimed_parent_workspace"] = True
        return out_work

    # ------------------------------------------------------------------
    # Step 3: WORK & pre-commit evaluation / blind check
    # ------------------------------------------------------------------

    async def submit_experiment(
        self,
        exploration_id: str | None = None,
        *,
        evaluation_mode: EvaluationMode = "full",
        experiment_spec: str | None = None,
        required_units: int = 1,
        expected_duration_seconds: int | None = None,
        target_metrics: list[MetricTarget] | None = None,
        probe_command: str | None = None,
        probe_summary: str | None = None,
        parent_notes: list[ParentExplorationNote] | None = None,
        supersede_queued_ids: list[str] | None = None,
        parent_exploration_ids: list[str] | None = None,
        causal_notes: str | None = None,
        external_refs: list[str] | None = None,
        knowledge_refs: list[str] | None = None,
        reusable_contributions: list[str] | None = None,
    ) -> dict[str, object]:
        """Queue `#N` to `Experimenter` (from `WORK`, `SELECT_DIRECTION`, or `STUDY`) and enter `AWAIT_EXPERIMENT`."""
        async with self._claim_step_exit("submit_experiment"):
            return await self._execute_submit_experiment(
                exploration_id=exploration_id,
                evaluation_mode=evaluation_mode,
                experiment_spec=experiment_spec,
                required_units=required_units,
                expected_duration_seconds=expected_duration_seconds,
                target_metrics=target_metrics,
                probe_command=probe_command,
                probe_summary=probe_summary,
                parent_notes=parent_notes,
                supersede_queued_ids=supersede_queued_ids,
                parent_exploration_ids=parent_exploration_ids,
                causal_notes=causal_notes,
                external_refs=external_refs,
                knowledge_refs=knowledge_refs,
                reusable_contributions=reusable_contributions,
            )

    async def _execute_submit_experiment(
        self,
        *,
        exploration_id: str | None,
        evaluation_mode: EvaluationMode,
        experiment_spec: str | None,
        required_units: int,
        expected_duration_seconds: int | None,
        target_metrics: list[MetricTarget] | None,
        probe_command: str | None,
        probe_summary: str | None,
        parent_notes: list[ParentExplorationNote] | None,
        supersede_queued_ids: list[str] | None,
        parent_exploration_ids: list[str] | None,
        causal_notes: str | None,
        external_refs: list[str] | None,
        knowledge_refs: list[str] | None,
        reusable_contributions: list[str] | None,
    ) -> dict[str, object]:
        if not self.workflow.has_team_experimenter():
            raise ToolError(
                "No `Experimenter` is configured on this team; evaluate locally and call `submit_for_check`."
            )
        slot = self.bound_slot
        if slot is None or slot.active_item_id is None:
            raise ToolError("No active exploration node is bound to this slot.")
        raw_eid = exploration_id if exploration_id is not None else slot.active_item_id
        eid = raw_eid.strip().lstrip("#")
        if eid != slot.active_item_id:
            raise ToolError(
                f"Cannot submit `#{eid}` from this slot; active bound node is `#{slot.active_item_id}`."
            )
        try:
            item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError as error:
            raise ToolError(str(error)) from error
        if item.status not in ("exploring", "selecting", "approved"):
            raise ToolError(
                f"Exploration `#{eid}` has status `{item.status}`; only `exploring`, `selecting`, or `approved` nodes can be submitted for experiment."
            )
        spec_md = (
            (experiment_spec.strip() or None)
            if experiment_spec is not None
            else item.experiment_spec
        )
        updates = await self._build_work_updates(
            eid,
            item,
            required_units=required_units,
            expected_duration_seconds=expected_duration_seconds,
            experiment_spec=spec_md,
            target_metrics=target_metrics,
            probe_command=probe_command,
            probe_summary=probe_summary,
            parent_notes=parent_notes,
            parent_exploration_ids=parent_exploration_ids,
            causal_notes=causal_notes,
            external_refs=external_refs,
            knowledge_refs=knowledge_refs,
            reusable_contributions=reusable_contributions,
        )
        item_preview, matches_verified = await self._prepare_experiment_queue_updates(
            item,
            updates,
            spec_md=spec_md,
            evaluation_mode=evaluation_mode,
        )

        validated_supersede_ids: tuple[str, ...] = ()
        pool_items_now: list[ExplorationItem] | None = None
        items_by_id: dict[str, ExplorationItem] | None = None
        if supersede_queued_ids or (parent_exploration_ids is not None and eid != BASELINE_ID):
            pool_items_now = self.workflow.exploration_pool.list()
            items_by_id = {
                item_id: existing
                for existing in pool_items_now
                if (item_id := (existing.exploration_id or "").strip())
            }
        if supersede_queued_ids and items_by_id is not None:
            validated_supersede_ids = tuple(
                sup_id
                for sup_id in self._validate_direction_supersede_ids(
                    supersede_queued_ids,
                    candidate_parents=item_preview.parent_exploration_ids,
                    items_by_id=items_by_id,
                )
                if sup_id != eid
            )
        if (
            parent_exploration_ids is not None
            and eid != BASELINE_ID
            and item_preview.parent_exploration_ids
            and pool_items_now is not None
            and items_by_id is not None
        ):
            was_merge = is_multi_parent_synthesis(item.parent_exploration_ids, items_by_id)
            new_parents = item_preview.parent_exploration_ids
            if is_multi_parent_synthesis(new_parents, items_by_id) and (
                not was_merge or set(new_parents) != set(item.parent_exploration_ids)
            ):
                self._enforce_synthesis_cadence_guard(
                    new_parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    superseded_queued_ids=validated_supersede_ids,
                    exclude_exploration_id=eid,
                    check_cadence_limits=not was_merge,
                )

        if validated_supersede_ids:
            await self._retire_superseded_queued_items(
                validated_supersede_ids,
                superseded_by_id=eid,
            )

        self._enqueue_prepared_experiment(
            eid,
            item=item,
            updates=updates,
            matches_verified=matches_verified,
            evaluation_mode=evaluation_mode,
            return_step=slot.state,
        )
        return {
            "exploration_id": eid,
            "status": "queued_for_experiment",
            "evaluation_mode": evaluation_mode,
            "next_step": str(ExplorerStep.AWAIT_EXPERIMENT),
        }

    async def _prepare_experiment_queue_updates(
        self,
        item: ExplorationItem,
        updates: dict[str, Any],
        *,
        spec_md: str | None,
        evaluation_mode: EvaluationMode,
    ) -> tuple[ExplorationItem, bool]:
        """Run shared workspace git-hygiene, fingerprinting, and submission validation before queueing."""
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            await asyncio.to_thread(
                ensure_pool_item_workspace_git_metadata,
                self.workflow.exploration_pool,
                item,
            )
            current_fp = await asyncio.to_thread(
                compute_workspace_fingerprint,
                Path(item.code_workspace_path),
            )
            updates["submitted_workspace_fingerprint"] = current_fp
            if (
                item.verified_workspace_fingerprint
                and current_fp == item.verified_workspace_fingerprint
            ):
                updates["verified_workspace_fingerprint"] = current_fp
            elif item.verified_workspace_fingerprint is not None:
                updates["verified_workspace_fingerprint"] = None
        current_fp_val = updates.get("submitted_workspace_fingerprint")
        matches_verified = bool(
            item.verified_workspace_fingerprint
            and (
                current_fp_val == item.verified_workspace_fingerprint
                if item.code_workspace_path
                else True
            )
        )
        item_preview = item.model_copy(
            update={k: v for k, v in updates.items() if k in ExplorationItem.model_fields}
        )
        try:
            self.workflow.validate_exploration_submission(
                item_preview,
                record_markdown=record_markdown(item_preview),
                experiment_spec=spec_md,
                evaluation_mode=evaluation_mode,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        return item_preview, matches_verified

    def _enqueue_prepared_experiment(
        self,
        eid: str,
        *,
        item: ExplorationItem,
        updates: dict[str, Any],
        matches_verified: bool,
        evaluation_mode: EvaluationMode,
        return_step: ExplorerStep,
    ) -> None:
        """Archive or reset prior unarchived rounds, persist `queued_for_experiment`, and enqueue `#eid`."""
        slot = self.bound_slot
        assert slot is not None
        has_unarchived = bool(
            item.status in ("exploring", "selecting")
            and not item.cleanup_pending
            and (
                item.experiment_result is not None
                or item.measurements
                or item.experiment_results
                or item.prior_stage_evaluations
            )
        )
        has_verified_screen = bool(
            has_unarchived
            and matches_verified
            and (
                any(m.status != "failed" and m.value is not None for m in item.measurements)
                or any(not r.checks or all(r.checks.values()) for r in item.experiment_results)
            )
        )
        archive_mode: Literal["retry", "advance"] | None = (
            ("advance" if has_verified_screen else "retry") if has_unarchived else None
        )
        updates["status"] = "queued_for_experiment"
        updates["estimated_seconds"] = None
        try:
            self.workflow.exploration_pool.update(eid, updates, reset_experiment=archive_mode)
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        slot.experiment_return_step = return_step
        slot.feedback = None
        self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
        self.workflow.experiments.enqueue_experiment(eid, evaluation_mode=evaluation_mode)

    async def submit_for_check(
        self,
        exploration_id: str | None = None,
        summary: str = "",
        *,
        causal_notes: str = "",
        probe_command: str | None = None,
        probe_summary: str | None = None,
        external_refs: list[str] | None = None,
        knowledge_refs: list[str] | None = None,
        reusable_contributions: list[str] | None = None,
        orthogonal_parallel_tracks: int | None = None,
    ) -> dict[str, object]:
        """Submit `#N` to `BLIND_CHECK` (from `WORK`, `SELECT_DIRECTION`, or `STUDY`); blind `Checker` settles `mature`, `reference`, `retire`, or `revise`."""
        async with self._claim_step_exit("submit_for_check"):
            return await self._execute_submit_for_check(
                exploration_id=exploration_id,
                summary=summary,
                causal_notes=causal_notes,
                probe_command=probe_command,
                probe_summary=probe_summary,
                external_refs=external_refs,
                knowledge_refs=knowledge_refs,
                reusable_contributions=reusable_contributions,
                orthogonal_parallel_tracks=orthogonal_parallel_tracks,
            )

    async def _execute_submit_for_check(
        self,
        *,
        exploration_id: str | None,
        summary: str,
        causal_notes: str,
        probe_command: str | None,
        probe_summary: str | None,
        external_refs: list[str] | None,
        knowledge_refs: list[str] | None,
        reusable_contributions: list[str] | None,
        orthogonal_parallel_tracks: int | None,
    ) -> dict[str, object]:
        slot = self.bound_slot
        if slot is None or slot.active_item_id is None:
            raise ToolError("No active exploration node is bound to this slot.")
        raw_eid = exploration_id if exploration_id is not None else slot.active_item_id
        eid = raw_eid.strip().lstrip("#")
        if eid != slot.active_item_id:
            raise ToolError(
                f"Cannot submit `#{eid}` for blind check from this slot; active bound node is `#{slot.active_item_id}`."
            )
        try:
            item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError as error:
            raise ToolError(str(error)) from error
        if item.status not in ("exploring", "selecting", "approved"):
            raise ToolError(
                f"Exploration `#{eid}` has status `{item.status}`; only `exploring`, `selecting`, or `approved` nodes can be submitted for check."
            )
        cleaned_summary = summary.strip()
        clean_reusable = (
            tuple(" ".join(entry.split()) for entry in reusable_contributions if str(entry).strip())
            if reusable_contributions is not None
            else None
        )

        updates: dict[str, Any] = {}
        if cleaned_summary:
            updates["analysis_summary"] = cleaned_summary
        if causal_notes.strip():
            clean_causal = causal_notes.strip()
            if item.causal_notes and clean_causal not in item.causal_notes:
                updates["causal_notes"] = f"{item.causal_notes}\n\n{clean_causal}"
            else:
                updates["causal_notes"] = clean_causal
        if probe_command is not None:
            updates["probe_command"] = probe_command.strip()
        if probe_summary is not None:
            updates["probe_summary"] = probe_summary.strip()
        if external_refs is not None:
            updates["external_refs"] = list(
                dict.fromkeys([*item.external_refs, *_normalize_external_refs(external_refs)])
            )
        if knowledge_refs is not None:
            updates["knowledge_refs"] = list(
                dict.fromkeys(
                    [
                        *item.knowledge_refs,
                        *(" ".join(r.split()) for r in knowledge_refs if str(r).strip()),
                    ]
                )
            )
        if clean_reusable is not None:
            updates["reusable_contributions"] = list(clean_reusable)
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            if not (item.verified_workspace_fingerprint or "").startswith("tree:"):
                await asyncio.to_thread(
                    ensure_pool_item_workspace_git_metadata,
                    self.workflow.exploration_pool,
                    item,
                )
            updates["submitted_workspace_fingerprint"] = await asyncio.to_thread(
                compute_workspace_fingerprint,
                Path(item.code_workspace_path),
            )

        preview_item = item.model_copy(
            update={k: v for k, v in updates.items() if k in ExplorationItem.model_fields}
        )
        if (
            eid != BASELINE_ID
            and not preview_item.direction_committed
            and not preview_item.experiment_results
            and not preview_item.measurements
        ):
            from forersi.workflow_runtimes.workspaces.provisioning import (
                is_populated_checkout_directory,
            )
            from forersi.workflows.sidecar.checker.checker import (
                is_verified_zero_code_diff_candidate,
            )

            def _is_empty_shell_submission() -> bool:
                artifacts_dir = self.workflow.exploration_pool.item_directory(eid) / "artifacts"
                has_artifacts = artifacts_dir.is_dir() and any(
                    p.is_file() for p in artifacts_dir.rglob("*")
                )
                if has_artifacts:
                    return False
                if not (
                    preview_item.code_workspace_path
                    and is_populated_checkout_directory(preview_item.code_workspace_path)
                ):
                    return True
                return is_verified_zero_code_diff_candidate(
                    self.workflow.exploration_pool,
                    preview_item,
                    is_baseline=False,
                )

            if await asyncio.to_thread(_is_empty_shell_submission):
                raise ToolError(
                    f"Cannot submit empty shell #{eid} for blind check: workspace has zero code "
                    "changes, zero experiment results, and no files in `artifacts/`. Pivot your "
                    "direction in place on this node (or record firsthand probe evidence in "
                    "`artifacts/` first) instead of retiring an empty node."
                )
        try:
            await asyncio.to_thread(
                self.workflow.validate_conclusion_submission,
                preview_item,
                analysis_summary=cleaned_summary,
                conclusion_markdown=record_markdown(preview_item),
            )
        except ValueError as error:
            raise ToolError(str(error)) from error

        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = max(
                self.workflow.checkpoint.suggested_orthogonal_tracks,
                int(orthogonal_parallel_tracks),
            )
        updates["status"] = "pending_confirmation"
        try:
            self.workflow.exploration_pool.update(eid, updates)
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error

        slot.pending_check = PendingCheckSubmission(
            exploration_id=eid,
            summary=cleaned_summary,
            reusable_contributions=clean_reusable,
            submission_token=uuid4().hex[:16],
        )
        slot.feedback = None
        self.step_next_state = ExplorerStep.BLIND_CHECK
        self.workflow.save_checkpoint()
        return {
            "exploration_id": eid,
            "next_step": str(ExplorerStep.BLIND_CHECK),
        }

    # ------------------------------------------------------------------
    # Internal validation helpers
    # ------------------------------------------------------------------

    async def _build_work_updates(
        self,
        eid: str,
        item: ExplorationItem,
        *,
        required_units: int,
        expected_duration_seconds: int | None,
        experiment_spec: str | None,
        target_metrics: list[MetricTarget] | None,
        probe_command: str | None,
        probe_summary: str | None,
        parent_notes: list[ParentExplorationNote] | None,
        parent_exploration_ids: list[str] | None,
        causal_notes: str | None,
        external_refs: list[str] | None,
        knowledge_refs: list[str] | None,
        reusable_contributions: list[str] | None,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {"required_units": max(1, int(required_units))}
        if expected_duration_seconds is not None and int(expected_duration_seconds) > 0:
            updates["expected_duration_seconds"] = int(expected_duration_seconds)
        if experiment_spec is not None:
            updates["experiment_spec"] = experiment_spec
        if target_metrics is not None:
            updates["target_metrics"] = target_metrics
        if probe_command is not None:
            updates["probe_command"] = probe_command.strip()
        if probe_summary is not None:
            updates["probe_summary"] = probe_summary.strip()
        note_parts: list[str] = []
        if causal_notes is not None and causal_notes.strip():
            note_parts.append(causal_notes.strip())
        elif causal_notes is None and item.causal_notes:
            note_parts.append(item.causal_notes)
        if parent_notes:
            formatted = "\n".join(
                f"- Parent `#{e.parent_id.strip().lstrip('#')}`: {e.note.strip()}"
                for e in parent_notes
                if e.parent_id.strip() and e.note.strip()
            )
            if formatted and formatted not in "\n".join(note_parts):
                note_parts.append(formatted)
        if causal_notes is not None or parent_notes:
            updates["causal_notes"] = "\n\n".join(note_parts).strip()
        if external_refs is not None:
            updates["external_refs"] = list(
                dict.fromkeys([*item.external_refs, *_normalize_external_refs(external_refs)])
            )
        if knowledge_refs is not None:
            updates["knowledge_refs"] = list(
                dict.fromkeys(
                    [
                        *item.knowledge_refs,
                        *(" ".join(r.split()) for r in knowledge_refs if str(r).strip()),
                    ]
                )
            )
        if reusable_contributions is not None:
            updates["reusable_contributions"] = [
                " ".join(e.split()) for e in reusable_contributions if str(e).strip()
            ]
        if parent_exploration_ids is not None:
            if eid == BASELINE_ID:
                if parent_exploration_ids:
                    raise ToolError(
                        "Baseline `#0` has no parents; pass `parent_exploration_ids=[]`."
                    )
            else:
                if (
                    item.status in SETTLED_EXPLORATION_STATUSES
                    or item.status == "pending_confirmation"
                ):
                    raise ToolError(
                        f"Parents of `#{eid}` cannot be updated while `status={item.status!r}`."
                    )
                cleaned_raw = [
                    cleaned
                    for raw in parent_exploration_ids
                    if isinstance(raw, str) and (cleaned := raw.strip().lstrip("#"))
                ]
                if eid in cleaned_raw:
                    raise ToolError(f"Exploration `#{eid}` cannot list itself as a parent.")
                if len(parent_exploration_ids) == 0:
                    updated_parents: list[str] = []
                    chosen_primary: str | None = None
                else:
                    try:
                        updated_parents, chosen_primary = validate_and_select_parent_anchors(
                            self.workflow.exploration_pool,
                            parent_exploration_ids,
                        )
                    except ValueError as error:
                        raise ToolError(str(error)) from error
                if eid in updated_parents:
                    raise ToolError(f"Exploration `#{eid}` cannot list itself as a parent.")
                old_parents = {
                    p.strip().lstrip("#") for p in item.parent_exploration_ids if p and p.strip()
                }
                new_parents = set(updated_parents)
                is_disjoint_pivot = (old_parents != new_parents) and not (old_parents & new_parents)
                if item.direction_committed and is_disjoint_pivot:
                    raise ToolError(
                        f"Pivoting committed node `#{eid}` from parents {sorted(old_parents)} to "
                        f"disjoint parents {updated_parents} requires updating its title and "
                        "expectations first; call "
                        "`set_parents(parent_exploration_ids=..., name=..., description=..., "
                        "expected_outcome=...)` before `submit_experiment`."
                    )
                updates["parent_exploration_ids"] = updated_parents
                if item.provisioned_from_parent_id is None:
                    updates["provisioned_from_parent_id"] = chosen_primary
        return updates

    def _validate_direction_supersede_ids(
        self,
        raw_supersede_ids: Sequence[str] | None,
        *,
        candidate_parents: Sequence[str],
        items_by_id: Mapping[str, ExplorationItem],
    ) -> tuple[str, ...]:
        if not raw_supersede_ids:
            return ()
        cleaned_ids = tuple(
            dict.fromkeys(
                clean_id
                for raw_id in raw_supersede_ids
                if isinstance(raw_id, str) and (clean_id := raw_id.strip().lstrip("#"))
            )
        )
        parent_set = set(candidate_parents)
        is_merge = is_multi_parent_synthesis(candidate_parents, items_by_id)
        for sup_id in cleaned_ids:
            if sup_id == BASELINE_ID:
                raise ToolError("Baseline `#0` cannot be superseded via `supersede_queued_ids`.")
            sup_item = items_by_id.get(sup_id)
            if sup_item is None:
                raise ToolError(f"`supersede_queued_ids` item `#{sup_id}` does not exist.")
            if sup_item.status != "queued_for_experiment":
                raise ToolError(
                    f"`supersede_queued_ids` item `#{sup_id}` has status `{sup_item.status}`; "
                    "only `queued_for_experiment` drafts can be superseded."
                )
            sup_parents = {
                clean_p
                for raw_p in sup_item.parent_exploration_ids
                if isinstance(raw_p, str) and (clean_p := raw_p.strip().lstrip("#"))
            }
            if is_merge:
                if not sup_parents or not (sup_parents <= parent_set):
                    raise ToolError(
                        f"Multi-parent merge cannot supersede queued `#{sup_id}` whose parents are not covered."
                    )
            elif (
                resolve_logical_seat_identity(
                    EXPLORERS_WORKGROUP_NAME, sup_item.explorer_name or ""
                )[0]
                != resolve_logical_seat_identity(EXPLORERS_WORKGROUP_NAME, self.agent_name)[0]
                and sup_parents != parent_set
            ):
                raise ToolError(
                    f"Single-parent submission cannot supersede peer queued item `#{sup_id}`."
                )
        return cleaned_ids

    def _enforce_synthesis_cadence_guard(
        self,
        parents: Sequence[str],
        *,
        pool_items: Sequence[ExplorationItem],
        items_by_id: Mapping[str, ExplorationItem],
        superseded_queued_ids: Sequence[str] = (),
        exclude_exploration_id: str | None = None,
        check_cadence_limits: bool = True,
    ) -> None:
        excluded_ids = set(superseded_queued_ids)
        if exclude_exploration_id:
            excluded_ids.add(exclude_exploration_id.strip().lstrip("#"))
        filtered = [
            it for it in pool_items if (it.exploration_id or "").strip() not in excluded_ids
        ]
        cand_set = set(parents)
        for existing in filtered:
            ex_id = (existing.exploration_id or "").strip()
            if (
                not ex_id
                or ex_id == BASELINE_ID
                or existing.status not in (*ACTIVE_EXPLORATION_STATUSES, "mature")
            ):
                continue
            ex_parents = tuple(
                dict.fromkeys(
                    clean_p
                    for raw_p in existing.parent_exploration_ids
                    if isinstance(raw_p, str) and (clean_p := raw_p.strip().lstrip("#"))
                )
            )
            if is_multi_parent_synthesis(ex_parents, items_by_id) and cand_set <= set(ex_parents):
                raise ToolError(
                    f"Multi-parent synthesis is already covered by `#{ex_id}` (`{existing.status}`). "
                    f"{_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
                )
        if not check_cadence_limits:
            return
        policy = self.workflow.effective_exploration_policy()
        cadence = summarize_synthesis_cadence(
            filtered,
            max_inflight_merges=policy.max_inflight_syntheses,
            min_non_merge_spacing=policy.min_non_merge_nodes_between_syntheses,
        )
        if policy.max_inflight_syntheses == 0:
            raise ToolError(
                f"Multi-parent synthesis is currently paused (`max_inflight_syntheses=0`). {_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
            )
        if cadence.active_merge_count >= policy.max_inflight_syntheses:
            raise ToolError(
                f"Synthesis cap reached ({cadence.active_merge_count}/{policy.max_inflight_syntheses}). "
                f"{_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
            )
        if (
            policy.min_non_merge_nodes_between_syntheses > 0
            and cadence.last_merge_id is not None
            and cadence.non_merge_nodes_since_last_merge
            < policy.min_non_merge_nodes_between_syntheses
        ):
            raise ToolError(
                f"Synthesis spacing requires {policy.min_non_merge_nodes_between_syntheses} non-merge "
                f"nodes since `#{cadence.last_merge_id}` (have {cadence.non_merge_nodes_since_last_merge}). "
                f"{_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
            )

    async def _retire_superseded_queued_items(
        self,
        supersede_ids: Sequence[str],
        *,
        superseded_by_id: str,
    ) -> None:
        retired_any = False
        for sup_id in supersede_ids:
            if not sup_id or sup_id in (superseded_by_id, BASELINE_ID):
                continue
            with suppress(FileNotFoundError):
                sup_item = self.workflow.exploration_pool.get(sup_id)
                if sup_item.status == "queued_for_experiment":
                    self.workflow.exploration_pool.update(
                        sup_id,
                        status="retired",
                        branch_stop_reason=f"Superseded by #{superseded_by_id}",
                    )
                    self.workflow.experiments.remove_from_queue(sup_id)
                    retired_any = True
        if retired_any:
            await asyncio.to_thread(
                reclaim_retired_workspaces,
                self.workflow.exploration_pool,
                self.workflow.workspaces_directory,
                protected_parent_ids=self.workflow.live_protected_workspace_ids(),
                shared_cache=self.workflow.shared_cache,
            )


class ExperimenterAgent(BaseAgent):
    """Evaluation environment, experiment execution, and objective result reporting owner."""

    role_name = "Experimenter"
    activity_kind = "measuring"
    enables_knowledge_search = True

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.made_progress_in_turn: bool = False
        self._turn_candidate_ids: list[str] = []
        self._turn_fallback_candidate_ids: tuple[str, ...] = ()

        tools = [
            register_agent_tool(self.complete_environment_study),
            register_agent_tool(self.list_experiment_queue),
            register_agent_tool(self.claim_experiment),
            register_agent_tool(self.submit_result),
            register_agent_tool(self.schedule_checkin),
            register_agent_tool(self.return_experiment),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def reset_turn_tracking(self, fallback_candidate_ids: Sequence[str] = ()) -> None:
        """Reset per-turn progress flags and candidate usage attribution before a turn."""
        self.made_progress_in_turn = False
        self._turn_candidate_ids.clear()
        self._turn_fallback_candidate_ids = tuple(
            dict.fromkeys(
                clean for raw in fallback_candidate_ids if (clean := str(raw).strip().lstrip("#"))
            )
        )

    def extra_accessible_directories(self) -> tuple[Path, ...]:
        """Grant `Experimenter` direct access to the isolated `private_eval` directory outside `<session>`."""
        private_dir = self.workflow.experiments.private_eval_dir()
        return prune_covered_directories((*super().extra_accessible_directories(), private_dir))

    def _record_turn_candidate_id(self, candidate_id: str) -> None:
        clean = candidate_id.strip().lstrip("#")
        if clean and clean not in self._turn_candidate_ids:
            self._turn_candidate_ids.append(clean)

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose active candidate IDs for this seat (`claimed` while waiting; per-turn handled IDs while running)."""
        if self.state == AgentState.SLEEPING:
            return ()
        if self.state != AgentState.RUNNING:
            return self.workflow.experiments.claimed_candidate_ids_for_seat(self.agent_name)
        if self._turn_candidate_ids:
            return tuple(self._turn_candidate_ids)
        if self._turn_fallback_candidate_ids:
            return self._turn_fallback_candidate_ids
        if claimed := self.workflow.experiments.claimed_candidate_ids_for_seat(self.agent_name):
            return claimed
        return ()

    def has_inflight_external_wait(self) -> bool:
        """Return `True` when this seat has a self-scheduled background check-in timer."""
        return self.workflow.experiments.has_pending_checkin(self.agent_name)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Surface this seat's worker directory, peer dirs, check-in note, and queue on rotation."""
        driver = self.workflow.experiments
        worker_path = driver.worker_dir(self.agent_name)
        checkin_note = driver.checkin_note(self.agent_name)
        lines = [
            f"- Experimenter `{self.agent_name}` working dir: `{worker_path}` "
            f"(queued candidates: {list(driver.fifo_queue)})",
        ]
        if checkin_note:
            lines.append(f"- Active background check-in note: {checkin_note}")
        return tuple(lines)

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
        """Wake `ExperimenterDriver` immediately when a peer or oversight message arrives."""
        _ = sender
        self.workflow.experiments.notify_queue()

    async def complete_environment_study(self, summary: str = "") -> dict[str, object]:
        """Mark initial evaluation environment ready in `runtime/eval/workers/<seat>/`."""
        self.require_tool_submission("complete_environment_study")
        worker_path = self.workflow.experiments.worker_dir(self.agent_name)
        self.workflow.experiments.env_ready = True
        self.workflow.experiments.notify_queue()
        self.workflow.explorers.wake_all()
        self.workflow.save_checkpoint()
        return {
            "env_ready": True,
            "worker_dir": str(worker_path),
            "summary": summary.strip(),
        }

    async def list_experiment_queue(self) -> dict[str, object]:
        """Return the full evaluation queue across all pending and in-progress candidates.

        Explorer `experiment_spec` entries describe what question or invariant to verify; any
        attached command is advisory only. Experimenter holds full authority to optimize, batch,
        tier, warm-reuse, or replace execution commands (using `label` + `#0` re-run if criteria change).
        """
        entries = await asyncio.to_thread(
            self.workflow.experiments.list_queue,
            observer_seat=self.agent_name,
        )
        return {
            "count": len(entries),
            "queue": entries,
            "worker_dir": str(self.workflow.experiments.worker_dir(self.agent_name)),
            "peers": self.workflow.experiments.peer_worker_dirs(self.agent_name),
        }

    async def claim_experiment(self, candidate_ids: list[str]) -> dict[str, object]:
        """Atomically claim one or more queued `candidate_ids` before launching evaluation jobs.

        Prevents sibling Experimenters from double-running the same candidate and persists
        ownership across pause/resume restarts. Skip any candidate returned in `already_claimed_by`.
        """
        if not candidate_ids:
            raise ToolError("Pass at least one candidate ID to `claim_experiment`.")
        result = self.workflow.experiments.claim_candidates(self.agent_name, candidate_ids)
        claimed_raw = result.get("claimed")
        if isinstance(claimed_raw, list):
            for cid in claimed_raw:
                self._record_turn_candidate_id(str(cid))
        return result

    async def submit_result(
        self,
        result: ExperimentResultRecord | None = None,
        results: list[ExperimentResultRecord] | None = None,
        *,
        keep_queued: bool = False,
    ) -> dict[str, object]:
        """Submit one or a batch of pure objective `ExperimentResultRecord` entries.

        Pass `result={...}` for a single candidate or `results=[{...}, ...]` for a batch.
        Set `keep_queued=True` when reporting an intermediate fast-screen / stage result and
        immediately continuing a follow-up full evaluation on the same checkout without waking
        or bouncing back to the Explorer; the response includes `next_run_directory` for the
        next stage's outputs. Default `keep_queued=False` settles the queue entry and wakes
        the Explorer immediately.
        """
        self.require_tool_submission("submit_result", allow_multiple=True)
        batch: list[ExperimentResultRecord] = []
        if result is not None:
            batch.append(result)
        if results:
            batch.extend(results)
        if not batch:
            raise ToolError("Pass `result={...}` or non-empty `results=[...]` to `submit_result`.")

        settled: list[dict[str, object]] = []
        for entry in batch:
            self._record_turn_candidate_id(entry.candidate_id)
            try:
                outcome = await asyncio.to_thread(
                    self.workflow.experiments.record_result,
                    entry,
                    experimenter_name=self.agent_name,
                    experimenter_model=self.agent_runtime.agent_config.model,
                    keep_queued=keep_queued,
                )
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error
            settled.append(outcome)
        self.made_progress_in_turn = True
        return {"submitted": len(settled), "keep_queued": keep_queued, "results": settled}

    async def schedule_checkin(
        self,
        wake_after_seconds: float,
        note: str = "",
        candidate_ids: list[str] | None = None,
        estimated_seconds_by_candidate: dict[str, int] | None = None,
        watch_pids: list[int] | None = None,
        watch_paths: list[str] | None = None,
        watch_done_paths: list[str] | None = None,
    ) -> dict[str, object]:
        """Schedule a `$0` check-in (`<= 0` sleeps until work arrives) with optional `watch_pids`/`watch_done_paths` completion wakeups.

        Pass `estimated_seconds_by_candidate` as each candidate's **total** expected wall-clock
        duration in seconds from experiment start (elapsed + remaining, never remaining time
        alone), used directly for progress display and `OVERDUE` detection.
        """
        self.require_tool_submission("schedule_checkin", allow_multiple=True)
        result = self.workflow.experiments.schedule_checkin(
            self.agent_name,
            wake_after_seconds=wake_after_seconds,
            note=note,
            candidate_ids=candidate_ids,
            estimated_seconds_by_candidate=estimated_seconds_by_candidate,
            watch_pids=watch_pids,
            watch_paths=watch_paths,
            watch_done_paths=watch_done_paths,
        )
        for cid in self.workflow.experiments.claimed_candidate_ids_for_seat(self.agent_name):
            self._record_turn_candidate_id(cid)
        return result

    async def return_experiment(
        self,
        exploration_id: str,
        reason: str,
    ) -> dict[str, object]:
        """Return a crashing or unrunnable candidate (including greenfield `#0`) to its Explorer for fixing."""
        self.require_tool_submission("return_experiment", allow_multiple=True)
        self._record_turn_candidate_id(exploration_id)
        try:
            outcome = await asyncio.to_thread(
                self.workflow.experiments.return_experiment,
                exploration_id,
                reason=reason,
                experimenter_name=self.agent_name,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        self.made_progress_in_turn = True
        return outcome


def persist_discovered_reference_landmarks(
    session_directory: Path,
    landmarks: Sequence[DiscoveredReferenceLandmark | ReferenceLandmark] | None,
    superseded_labels: Sequence[str] | None = None,
    *,
    no_external_benchmarks: bool | None = None,
) -> tuple[Path, int]:
    """Atomically merge and persist discovered landmarks via single-owner `write_discovered_landmarks`."""
    normalized: list[ReferenceLandmark | dict[str, object]] = [
        item if isinstance(item, ReferenceLandmark) else item.model_dump(mode="json")
        for item in (landmarks or ())
    ]
    target_path = write_discovered_landmarks(
        session_directory,
        normalized,
        tuple(superseded_labels or ()),
        no_external_benchmarks=no_external_benchmarks,
    )
    return target_path, len(read_reference_landmarks(session_directory))
