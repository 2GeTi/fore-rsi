# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents (`CoordinatorAgent`, `ExplorerAgent`, `ExperimenterAgent`) and step-gated MCP tools."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.evaluation.report import (
    ExperimentResultRecord,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationNameInput,
    ExplorationSubmission,
    is_genuine_external_reference,
    is_multi_parent_synthesis,
    record_markdown,
    summarize_synthesis_cadence,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.exploration_pool.models import (
    NODE_PREFIX_PATH_RE,
    looks_like_local_file_path_description,
)
from forersi.workflow_runtimes.exploration_pool.task import ReferenceBenchmark
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    build_default_healthy_role_skeleton,
    commit_coordinator_task_submission,
    record_operator_intent,
    resolve_coordinator_task_submission,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ReferenceLandmark,
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentTurnError,
    is_conversation_local_turn_fault,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    is_abstract_or_landing_stub_file,
    probe_network_reachability,
)
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.hotspots import write_codebase_hotspots
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint
from forersi.workflow_runtimes.workspaces.reclamation import (
    WorkspaceReplacement,
    promote_provisioned_workspace,
    provision_workspace_from_parent,
    reclaim_retired_workspaces,
    resolve_parent_checkout_source,
)

from .checkpoint import (
    EvaluationMode,
    NextAction,
    TargetProfileStudyMode,
    is_canonical_evaluation_mode,
)
from .reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    commit_reference_adoption,
    format_adoption_plan_for_review,
    is_uncalibrated_shell_target_profile,
    plan_reference_adoption,
)
from .state_machine import ExplorerSlot, ExplorerStep, PendingConclusionSubmission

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


class ParentExplorationNote(BaseModel):
    """Structured per-parent attribution note avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    parent_id: SingleLineText = Field(description="Parent exploration ID (e.g. `'0'` or `'#2'`).")
    note: RequiredText = Field(
        description="Concrete contribution or delta relative to `parent_id`."
    )


DOMAIN_TOOL_ERRORS = (ValidationError, ValueError, OSError, RuntimeError)
_SINGLE_ANCHOR_BRANCH_GUIDANCE = (
    "Branch from a single verified anchor (the current score leader, a specialist or leaner "
    "earlier `mature` node, an unabsorbed `mature` stepping stone, or `#0`) and submit a "
    "fresh-mechanism exploration in this same turn instead."
)


def _resolve_cached_literature_ref_path(ref: str, literature_dir: Path | None) -> Path | None:
    """Resolve a `cache/literature/...` external reference onto an existing file path when present."""
    normalized = ref.replace("\\", "/").strip()
    if normalized.startswith(("http://", "https://")):
        return None
    direct = Path(normalized).expanduser()
    if direct.is_file():
        return direct
    if literature_dir is not None:
        lower = normalized.lower()
        marker = "cache/literature/"
        idx = lower.find(marker)
        if idx >= 0:
            rel = normalized[idx + len(marker) :].lstrip("/")
            if rel:
                candidate = literature_dir / rel
                if candidate.is_file():
                    return candidate
    return None


def _normalize_and_validate_external_refs(
    external_refs: Sequence[str] | None,
    *,
    is_baseline: bool,
    literature_dir: Path | None = None,
) -> list[str]:
    """Normalize `external_refs`, rejecting local workspace paths and cached abstract-only HTML stubs."""
    cleaned = [" ".join(r.split()) for r in (external_refs or ()) if str(r).strip()]
    if not is_baseline and cleaned:
        invalid = [r for r in cleaned if not is_genuine_external_reference(r)]
        if invalid:
            raise ValueError(
                f"`external_refs` entries {invalid} look like local workspace, session, or "
                "container paths rather than external primary sources. Pass external URLs "
                "(`https://...`), paper IDs (`arxiv:...`, `doi:...`, `openreview:...`), external "
                "repositories (`<org>/<repo>`, `github.com/...`), or `SharedCache` paths under "
                "`cache/repos/...` and `cache/literature/...` (pass session or mounted "
                "`knowledge/<category>/<slug>.md` paths in `knowledge_refs=[...]` instead, or leave "
                "`external_refs=[]` when no external source applies)."
            )
        abstract_stubs: list[str] = []
        for ref in cleaned:
            resolved_lit = _resolve_cached_literature_ref_path(ref, literature_dir)
            if resolved_lit is not None and is_abstract_or_landing_stub_file(resolved_lit):
                abstract_stubs.append(ref)
        if abstract_stubs:
            raise ValueError(
                f"`external_refs` entries {abstract_stubs} point to abstract/landing HTML stub "
                "pages in `cache/literature/` rather than genuine full-text documents. Fetch the "
                "full-text PDF (`arxiv.org/pdf/...`), full HTML paper (`arxiv.org/html/...`), "
                "LaTeX source, official tutorial, or shallow-cloned repository into "
                "`cache/literature/` or `cache/repos/` and inspect its derivations or code before citing it."
            )
    return cleaned


def _clean_supersede_ids(
    raw_ids: Sequence[str] | None,
    *,
    exclude_eid: str | None = None,
) -> tuple[str, ...]:
    excluded = {BASELINE_ID}
    if exclude_eid:
        excluded.add(exclude_eid.strip().lstrip("#"))
    return tuple(
        dict.fromkeys(
            clean_id
            for raw_id in (raw_ids or ())
            if isinstance(raw_id, str)
            and (clean_id := raw_id.strip().lstrip("#"))
            and clean_id not in excluded
        )
    )


type MetricDirection = Literal["higher", "lower"]
type ReferenceLandmarkKind = Literal[
    "oss_floor",
    "official_reference",
    "leaderboard_target",
    "theoretical_bound",
]


class DiscoveredReferenceLandmark(ReferenceBenchmark):
    """Calibrated external reference anchor persisted to `<session>/reference_landmarks.json`."""

    model_config = ConfigDict(extra="forbid")
    condition: str = Field(
        default="default",
        description="Evaluation condition matching `#0` (`ExperimentMetricResult.condition`).",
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
        """Publish or revise the task declaration via `task_submission` or `submission_file`, persisting `operator_intent.md`."""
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
            default_quotas: list[tuple[str, int]] = [("Explorer", max(1, unit_count))]
            if unit_count > 0:
                default_quotas.append(("Experimenter", unit_count))
            default_quotas.extend((("Checker", 1), ("Watchdog", 1)))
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
            s.active_item_id is None and s.suggested_direction == cleaned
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
    """Stateful research and engineering worker driven by `EXPLORER_STATE_GRAPH`."""

    role_name = "Explorer"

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
        self.step_completed_ready: bool = False
        self._inline_screen_rounds_in_turn: int = 0
        self._settled_inline_screen_in_turn: bool = False

        tools = [
            register_agent_tool(self.complete_primary_study),
            register_agent_tool(self.submit_reference_adoption),
            register_agent_tool(self.submit_exploration_item),
            register_agent_tool(self.request_primary_study),
            register_agent_tool(self.report_no_viable_direction),
            register_agent_tool(self.submit_exploration_update),
            register_agent_tool(self.switch_primary_parent),
            register_agent_tool(self.submit_next_action),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    # ------------------------------------------------------------------
    # Read-only state queries
    # ------------------------------------------------------------------

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Surface active slot step, node checkout, record, and artifacts on Turn-1 boundary rotation cards."""
        slot = self.bound_slot
        if slot is None:
            return ()
        lines = [
            f"- Slot #{slot.slot_index}: next_step=`{slot.state}`, active_item=`{slot.active_item_id or 'none'}`"
        ]
        if slot.active_item_id:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(slot.active_item_id)
                item_dir = self.workflow.exploration_pool.item_directory(
                    slot.active_item_id, item.name
                )
                lines.append(
                    f"- Active node `#{slot.active_item_id}` (`{item.name}`, status=`{item.status}`, "
                    f"parents={list(item.parent_exploration_ids)}): workspace=`{item.code_workspace_path}`, "
                    f"record=`{item_dir / item.exploration_record_path}`, artifacts=`{item_dir / 'artifacts'}`"
                )
        if slot.feedback:
            lines.append(f"- Pending step feedback: {slot.feedback}")
        return tuple(lines)

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose the active node ID bound to this Explorer for `agent_states.json`, usage, and `InFlightPulseMonitor`."""
        if self.bound_slot is not None and self.bound_slot.active_item_id:
            return (self.bound_slot.active_item_id,)
        return ()

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while waiting at zero tokens on `Experimenter` or blind `Checker`."""
        return self.bound_slot is not None and self.bound_slot.is_waiting_externally_at(
            self.step_next_state
        )

    # ------------------------------------------------------------------
    # Prompt refresh and step-gated MCP tool mutations
    # ------------------------------------------------------------------

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
        """Wake `ExplorerPoolDriver` when a direct peer or oversight notice arrives."""
        _ = sender
        self.workflow.explorers.wake_all(reconsider_parked=False)

    async def complete_primary_study(
        self,
        study_mode: TargetProfileStudyMode = "cold_start",
        orthogonal_parallel_tracks: int | None = None,
        summary: str = "",
        discovered_landmarks: list[DiscoveredReferenceLandmark] | None = None,
        superseded_landmark_labels: list[str] | None = None,
        *,
        no_external_benchmarks: bool = False,
        continue_study: bool = False,
    ) -> dict[str, object]:
        """Advance or complete `STUDY_PRIMARY` while persisting `target_profile.md` and `reference_landmarks.json`."""
        self.require_tool_submission("complete_primary_study")
        if not continue_study and not self.workflow.target_profile_path.is_file():
            raise ToolError(
                f"Write `{self.workflow.target_profile_path}` on disk before finishing `complete_primary_study(continue_study=False)`."
            )
        if discovered_landmarks and no_external_benchmarks:
            raise ToolError(
                "Pass either `discovered_landmarks=[...]` or `no_external_benchmarks=True`, not both."
            )
        cleaned_summary = summary.strip()
        if study_mode == "refresh_reference_ceiling" and not cleaned_summary:
            raise ToolError(
                "Record fresh external ceiling-gap findings in `summary` before settling `refresh_reference_ceiling`."
            )
        if not continue_study:
            prospective_landmarks = list(read_reference_landmarks(self.workflow.session_directory))
            if superseded_landmark_labels:
                superseded_clean = {
                    lbl.strip() for lbl in superseded_landmark_labels if str(lbl).strip()
                }
                prospective_landmarks = [
                    lm
                    for lm in prospective_landmarks
                    if lm.label not in superseded_clean
                    and f"{lm.condition}/{lm.label}" not in superseded_clean
                ]
            has_landmarks_after = bool(discovered_landmarks) or bool(prospective_landmarks)
            has_open_problem_confirm = no_external_benchmarks or (
                not discovered_landmarks
                and read_no_external_benchmarks_confirmed(self.workflow.session_directory)
            )
            if not has_landmarks_after and not has_open_problem_confirm:
                raise ToolError(
                    "Calibrate structured external floors and targets via `discovered_landmarks=[...]` "
                    f"before finishing `complete_primary_study(continue_study=False)` so `{self.workflow.reference_landmarks_path}` "
                    "is persisted on disk (or pass `no_external_benchmarks=True` only on a genuinely open problem "
                    "with zero external open-source baselines, official references, or leaderboard benchmarks)."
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
            or (not continue_study and not self.workflow.reference_landmarks_path.is_file())
        ):
            seed_landmarks = (
                discovered_landmarks
                if discovered_landmarks is not None
                else list(read_reference_landmarks(self.workflow.session_directory))
            )
            _, landmarks_count = persist_discovered_reference_landmarks(
                self.workflow.session_directory,
                seed_landmarks,
                superseded_landmark_labels,
                no_external_benchmarks=no_external_benchmarks,
            )
            self.workflow.request_report_refresh()
        next_round = self.workflow.checkpoint.study_rounds + 1
        self.workflow.checkpoint.study_rounds = next_round
        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = int(orthogonal_parallel_tracks)

        if continue_study:
            self.step_next_state = ExplorerStep.STUDY_PRIMARY
        else:
            if study_mode == "calibrate_baseline":
                self.workflow.checkpoint.target_profile_baseline_calibrated = True
            elif study_mode == "cold_start" and not is_uncalibrated_shell_target_profile(
                self.workflow.target_profile_path
            ):
                baseline_measured = bool(self.workflow.checkpoint.baseline_settled)
                if not baseline_measured:
                    with suppress(FileNotFoundError, OSError, ValueError):
                        base_item = self.workflow.exploration_pool.get(BASELINE_ID)
                        baseline_measured = bool(
                            base_item.measurements or base_item.experiment_result is not None
                        )
                if baseline_measured:
                    self.workflow.checkpoint.target_profile_baseline_calibrated = True
            elif study_mode == "refresh_reference_ceiling":
                self.workflow.checkpoint.inherited_target_profile_sha256 = ""
                self.workflow.checkpoint.target_profile_baseline_calibrated = True
            elif study_mode == "restudy_impasse":
                self.workflow.checkpoint.impasse_restudy_pending = False
            self.workflow.refresh_baseline_profile_calibration()

            has_baseline = self.workflow.has_baseline_item()
            slot_index = self.bound_slot.slot_index if self.bound_slot is not None else None
            peer_owns_base = self.workflow.explorers.baseline_claim_owner_slot not in (
                None,
                slot_index,
            )
            if not has_baseline and not peer_owns_base:
                self.step_next_state = (
                    ExplorerStep.ADOPT_REFERENCE
                    if self.workflow.reference_sessions
                    else ExplorerStep.PREPARE_BASELINE
                )
                if slot_index is not None:
                    self.workflow.explorers.baseline_claim_owner_slot = slot_index
            else:
                self.step_next_state = ExplorerStep.SELECT_DIRECTION
                self.workflow.explorers.wake_all()

        self.workflow.save_checkpoint()
        if not continue_study:
            self.workflow.notify_knowledge_curation_progress()
        out: dict[str, object] = {
            "completed_study_mode": study_mode,
            "continue_study": bool(continue_study),
            "study_rounds": next_round,
            "next_step": str(self.step_next_state),
            "summary": cleaned_summary,
        }
        if landmarks_count is not None:
            out["reference_landmarks_path"] = str(self.workflow.reference_landmarks_path)
            out["landmarks_recorded"] = landmarks_count
        return out

    async def request_primary_study(self, knowledge_gap: str) -> dict[str, object]:
        """Claim single-writer `STUDY_PRIMARY` from `SELECT_DIRECTION` when another slot does not hold it."""
        self.require_tool_submission("request_primary_study")
        cleaned = knowledge_gap.strip()
        if not cleaned:
            raise ToolError("`knowledge_gap` must describe what primary paper or repo to study.")
        owner = self.workflow.explorers.primary_study_owner_slot
        if self.bound_slot is not None and owner not in (None, self.bound_slot.slot_index):
            self.step_next_state = ExplorerStep.SELECT_DIRECTION
            return {
                "acquired": False,
                "owner_slot": owner,
                "next_step": str(ExplorerStep.SELECT_DIRECTION),
                "knowledge_gap": cleaned,
                "message": "Another slot already holds single-writer STUDY_PRIMARY; choose an orthogonal mechanism instead.",
            }
        if self.bound_slot is not None:
            await self.workflow.explorers.release_slot_scratch_workspace(self.bound_slot)
            self.workflow.explorers.primary_study_owner_slot = self.bound_slot.slot_index
            self.bound_slot.study_mode = "self_requested"
            self.bound_slot.feedback = cleaned
        self.step_next_state = ExplorerStep.STUDY_PRIMARY
        return {
            "acquired": True,
            "next_step": str(ExplorerStep.STUDY_PRIMARY),
            "knowledge_gap": cleaned,
        }

    async def report_no_viable_direction(self, reason: str) -> dict[str, object]:
        """Park this Explorer slot at 0 tokens after waking Watchdog, or route to `STUDY_PRIMARY` on deadlock."""
        self.require_tool_submission("report_no_viable_direction")
        cleaned_reason = reason.strip()
        if self.bound_slot is not None:
            await self.workflow.explorers.release_slot_scratch_workspace(self.bound_slot)
            # Consume a declined requested direction so queued follow-ups are not blocked behind it.
            self.bound_slot.suggested_direction = None
            next_step = self.workflow.explorers.resolve_all_parked_impasse(
                self.bound_slot,
                reason=cleaned_reason,
                member_name=self.get_full_name(),
            )
            self.step_next_state = next_step
            return {
                "parked": self.bound_slot.no_viable_direction_parked,
                "next_step": str(next_step),
                "reason": cleaned_reason,
            }
        summary_reason = " ".join(cleaned_reason.split())[:180]
        self.workflow.request_watchdog_review(
            f"explorer_reported_no_viable_direction("
            f"member={self.get_full_name()},reason={summary_reason or 'unspecified'})"
        )
        self.step_next_state = ExplorerStep.SELECT_DIRECTION
        return {
            "parked": True,
            "next_step": str(ExplorerStep.SELECT_DIRECTION),
            "reason": cleaned_reason,
        }

    async def submit_reference_adoption(
        self,
        nodes: list[ReferenceNodeSelection],
        rationale: str,
        knowledge_sessions: list[str] | None = None,
    ) -> dict[str, object]:
        """Adopt verified `--reference` frontier nodes after blind `Checker` verification."""
        self.require_tool_submission("submit_reference_adoption")
        if self.workflow.has_baseline_item():
            raise ToolError(
                "Baseline `#0` already exists; `--reference` adoption runs only on an empty pool."
            )
        try:
            submission = ReferenceAdoptionSubmission(
                nodes=nodes,
                knowledge_sessions=knowledge_sessions or [],
                rationale=rationale,
            )
            plan = await asyncio.to_thread(
                plan_reference_adoption,
                submission,
                workflow=self.workflow,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error

        plan_text = format_adoption_plan_for_review(plan)
        try:
            (
                approved,
                checker_reason,
                checker_name,
                checker_model,
            ) = await self.workflow.checker_sidecar.review_reference_adoption(self, plan_text)
        except AgentTurnError as checker_err:
            if is_conversation_local_turn_fault(checker_err, include_exhausted_transient=True):
                raise ToolError(
                    f"Blind Checker failed to complete `--reference` adoption verification after "
                    f"a fresh blank-slate retry ({checker_err}); retry `submit_reference_adoption` "
                    "or register `#0` directly via `submit_exploration_item`."
                ) from checker_err
            raise
        if not approved:
            raise ToolError(f"Blind Checker rejected `--reference` adoption: {checker_reason}")

        committed_ids = await asyncio.to_thread(
            commit_reference_adoption,
            plan,
            workflow=self.workflow,
            workgroup_name=self.workgroup.workgroup_name,
            explorer_name=self.agent_name,
            checker_name=checker_name,
            checker_reason=checker_reason,
            checker_model=checker_model,
        )
        self.workflow.experiments.reference_adoption_resolved = True
        self.workflow.experiments.notify_queue()
        if committed_ids:
            self.workflow.checkpoint.baseline_settled = True
            profile_sha = self.workflow._current_target_profile_sha256()
            self.workflow.checkpoint.inherited_target_profile_sha256 = profile_sha
            self.workflow.checkpoint.baseline_measured_profile_sha256 = profile_sha
            needs_opening_calibration = (
                not self.workflow.target_profile_path.is_file()
                or is_uncalibrated_shell_target_profile(self.workflow.target_profile_path)
            )
            if needs_opening_calibration:
                self.workflow.checkpoint.target_profile_baseline_calibrated = False
                if self.bound_slot is not None:
                    self.bound_slot.study_mode = "calibrate_baseline"
                    self.workflow.explorers.primary_study_owner_slot = self.bound_slot.slot_index
                self.step_next_state = ExplorerStep.STUDY_PRIMARY
            else:
                self.workflow.checkpoint.target_profile_baseline_calibrated = True
                self.step_next_state = ExplorerStep.SELECT_DIRECTION
            self.workflow.explorers.wake_all()
        else:
            self.step_next_state = ExplorerStep.PREPARE_BASELINE
        self.workflow.save_checkpoint()
        self.workflow.notify_knowledge_curation_progress()
        return {"adopted_ids": committed_ids, "checker": checker_name}

    async def submit_exploration_item(
        self,
        name: ExplorationNameInput,
        description: str,
        parent_exploration_ids: list[str] | None = None,
        code_workspace_path: str | None = None,
        required_units: int = 1,
        expected_duration_seconds: int | None = None,
        target_metrics: list[MetricTarget] | None = None,
        primary_parent_id: str | None = None,
        orthogonal_parallel_tracks: int | None = None,
        mechanism_family: str = "",
        external_refs: list[str] | None = None,
        knowledge_refs: list[str] | None = None,
        probe_command: str = "",
        probe_summary: str = "",
        experiment_spec: str | None = None,
        supersede_queued_ids: list[str] | None = None,
    ) -> dict[str, object]:
        """Register `#0` baseline (`PREPARE_BASELINE`) or a new candidate `#k` (`SELECT_DIRECTION`)."""
        self.require_tool_submission("submit_exploration_item")
        slot = self.bound_slot
        assert slot is not None
        is_baseline = not self.workflow.has_baseline_item()
        chosen_parent = BASELINE_ID
        search_roots: list[Path] = [
            self.workflow.session_directory,
            self.workflow.workspaces_directory,
            self.agent_runtime.effective_working_directory(),
        ]
        if code_workspace_path and code_workspace_path.strip():
            with suppress(OSError, ValueError):
                search_roots.append(Path(code_workspace_path.strip()).expanduser())
        node_roots: dict[str, list[Path]] = {}
        candidate_node_ids: list[str] = []
        if not is_baseline:
            for raw_pid in parent_exploration_ids or (BASELINE_ID,):
                clean_pid = str(raw_pid or "").strip().lstrip("#")
                if clean_pid and clean_pid not in candidate_node_ids:
                    candidate_node_ids.append(clean_pid)
        desc_stripped = description.strip().strip("`'\"")
        if node_match := NODE_PREFIX_PATH_RE.match(desc_stripped):
            ref_nid = node_match.group(1)
            if ref_nid not in candidate_node_ids:
                candidate_node_ids.append(ref_nid)
        for clean_pid in candidate_node_ids:
            with suppress(FileNotFoundError, OSError, ValueError):
                parent_item = self.workflow.exploration_pool.get(clean_pid)
                roots_for_node = node_roots.setdefault(clean_pid, [])
                if parent_item.code_workspace_path:
                    ws_p = Path(parent_item.code_workspace_path).expanduser()
                    roots_for_node.append(ws_p)
                    if not is_baseline:
                        search_roots.append(ws_p)
                item_dir = self.workflow.exploration_pool.item_directory(
                    clean_pid,
                    parent_item.name,
                )
                roots_for_node.append(item_dir)
        try:
            if looks_like_local_file_path_description(
                description,
                search_roots=search_roots,
                node_roots=node_roots,
            ):
                raise ValueError(
                    "`description` looks like a bare local file path rather than a plain-language "
                    "proposal summary. Pass a concise 2-4 sentence plain-text summary of the "
                    "bottleneck, mechanism change, quantitative expected net gain, and ceiling "
                    "directly in `description` (and record probe findings in `probe_summary`)."
                )
            if is_baseline:
                parents: list[str] = []
            else:
                parents, chosen_parent = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids or [BASELINE_ID],
                    primary_parent_id=primary_parent_id,
                )

            spec_md = (
                experiment_spec.strip()
                if (experiment_spec is not None and experiment_spec.strip())
                else None
            )
            clean_family = " ".join(mechanism_family.split())[:120]
            clean_refs = _normalize_and_validate_external_refs(
                external_refs,
                is_baseline=is_baseline,
                literature_dir=self.workflow.shared_cache.literature_dir,
            )
            clean_kb_refs = [" ".join(r.split()) for r in (knowledge_refs or []) if str(r).strip()]
            normalized_units = self._validate_requested_experiment_units(
                required_units,
                is_baseline=is_baseline,
                enforce_inventory_bound=(not is_baseline),
            )
            normalized_expected_dur = (
                int(expected_duration_seconds)
                if (expected_duration_seconds is not None and int(expected_duration_seconds) > 0)
                else None
            )
            sub = ExplorationSubmission(
                name=name.strip(),
                description=description.strip(),
                parent_exploration_ids=parents,
                code_workspace_path=code_workspace_path,
                experiment_spec=spec_md,
                required_units=normalized_units,
                expected_duration_seconds=normalized_expected_dur,
                target_metrics=target_metrics or [],
                mechanism_family=clean_family,
                external_refs=clean_refs,
                knowledge_refs=clean_kb_refs,
                probe_command=probe_command.strip(),
                probe_summary=probe_summary.strip(),
            )
            if not is_baseline:
                preview_record = record_markdown(
                    ExplorationItem(**sub.model_dump(), status="exploring")
                )
                self.workflow.validate_direction_submission(sub, preview_record)
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error

        validated_supersede_ids: tuple[str, ...] = ()
        if not is_baseline:
            pool_items_now = self.workflow.exploration_pool.list()
            items_by_id = {
                item_id: existing_item
                for existing_item in pool_items_now
                if (item_id := (existing_item.exploration_id or "").strip())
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
                )

        rev = self.workflow.task.current_task
        rev_num = rev.revision_number if rev is not None else 1

        if is_baseline:
            if not code_workspace_path or not Path(code_workspace_path).expanduser().is_dir():
                raise ToolError(
                    f"Create `#0` workspace under `{self.workflow.workspaces_directory}/0-<name>` "
                    "and pass its path in `code_workspace_path`."
                )
            ws_path = Path(code_workspace_path).expanduser().resolve()
            fp = await asyncio.to_thread(compute_workspace_fingerprint, ws_path)
            has_eval = spec_md is not None or bool(sub.target_metrics)
            queues_experiment = has_eval and self.workflow.has_team_experimenter()
            initial_status = "queued_for_experiment" if queues_experiment else "exploring"
            baseline_candidate = ExplorationItem(
                exploration_id=BASELINE_ID,
                name=sub.name,
                description=sub.description,
                parent_exploration_ids=[],
                code_workspace_path=str(ws_path),
                experiment_spec=spec_md,
                required_units=sub.required_units,
                expected_duration_seconds=sub.expected_duration_seconds,
                target_metrics=sub.target_metrics,
                mechanism_family=sub.mechanism_family,
                external_refs=sub.external_refs,
                knowledge_refs=sub.knowledge_refs,
                probe_command=sub.probe_command,
                probe_summary=sub.probe_summary,
                status=initial_status,
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=self.agent_runtime.agent_config.model,
                workflow_source=self.workflow.active_workflow_source(),
                submitted_workspace_fingerprint=fp,
            )
            try:
                self.workflow.validate_exploration_submission(
                    baseline_candidate,
                    record_markdown=record_markdown(baseline_candidate),
                    experiment_spec=spec_md if queues_experiment else None,
                    evaluation_mode="full" if queues_experiment else None,
                )
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error
            eid = self.workflow.exploration_pool.add(
                baseline_candidate,
                task_revision_number=rev_num,
            )
            await asyncio.to_thread(
                write_codebase_hotspots,
                ws_path,
                self.workflow.session_directory,
            )
            self.workflow.pin_node_workflow(eid)
            slot.active_item_id = eid
            slot.prose_fix_used = False
            self.workflow.experiments.reference_adoption_resolved = True
            if queues_experiment:
                self.workflow.experiments.enqueue_experiment(eid, evaluation_mode="full")
                self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            else:
                self.workflow.experiments.notify_queue()
                self.step_next_state = ExplorerStep.CONCLUDE_EXPLORATION
            self.workflow.explorers.wake_all()
            if self.workflow.target_profile_path.is_file():
                self.workflow.notify_knowledge_curation_progress()
            return {"exploration_id": eid, "status": initial_status}

        has_parent_source = (
            await asyncio.to_thread(
                resolve_parent_checkout_source,
                self.workflow.exploration_pool,
                chosen_parent,
            )
            is not None
        )
        eid = self.workflow.exploration_pool.add(
            ExplorationItem(
                name=sub.name,
                description=sub.description,
                parent_exploration_ids=parents,
                provisioned_from_parent_id=chosen_parent,
                experiment_spec=sub.experiment_spec,
                required_units=sub.required_units,
                expected_duration_seconds=sub.expected_duration_seconds,
                target_metrics=sub.target_metrics,
                mechanism_family=sub.mechanism_family,
                external_refs=sub.external_refs,
                knowledge_refs=sub.knowledge_refs,
                probe_command=sub.probe_command,
                probe_summary=sub.probe_summary,
                status="exploring",
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=self.agent_runtime.agent_config.model,
                workflow_source=self.workflow.active_workflow_source(),
            ),
            task_revision_number=rev_num,
        )
        await self._retire_superseded_queued_items(validated_supersede_ids, superseded_by_id=eid)
        explicit_ws = (
            Path(code_workspace_path).expanduser().resolve()
            if (code_workspace_path and Path(code_workspace_path).expanduser().is_dir())
            else None
        )
        scratch_ws = (
            Path(slot.scratch_workspace_path).resolve() if slot.scratch_workspace_path else None
        )
        default_target_ws = (
            self.workflow.workspaces_directory / f"{eid}-{slugify_workspace_label(sub.name)}"
        ).resolve()
        if explicit_ws is not None and (scratch_ws is None or explicit_ws != scratch_ws):
            target_ws = explicit_ws
            await self.workflow.explorers.release_slot_scratch_workspace(slot)
        else:
            target_ws = default_target_ws
            promoted_scratch = False
            if (
                scratch_ws is not None
                and scratch_ws.is_dir()
                and slot.scratch_parent_id == chosen_parent
                and not target_ws.exists()
            ):
                promoted_scratch = await asyncio.to_thread(
                    promote_provisioned_workspace,
                    scratch_ws,
                    target_ws,
                )
                if promoted_scratch:
                    self.workflow.explorers.clear_slot_scratch_workspace_binding(slot)
            if not promoted_scratch:
                await self.workflow.explorers.release_slot_scratch_workspace(slot)
                if not target_ws.exists() and has_parent_source:
                    provisioned_ok = await asyncio.to_thread(
                        provision_workspace_from_parent,
                        self.workflow.exploration_pool,
                        chosen_parent,
                        target_ws,
                    )
                    if not provisioned_ok:
                        target_ws.mkdir(mode=0o700, parents=True, exist_ok=True)
                elif not target_ws.exists():
                    target_ws.mkdir(mode=0o700, parents=True, exist_ok=True)

        self.workflow.exploration_pool.update(
            eid,
            code_workspace_path=str(target_ws),
        )
        self.workflow.pin_node_workflow(eid)
        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = max(
                self.workflow.checkpoint.suggested_orthogonal_tracks,
                int(orthogonal_parallel_tracks),
            )
        slot.active_item_id = eid
        slot.continuation_parent_id = None
        slot.suggested_direction = None
        slot.prose_fix_used = False
        slot.feedback = None
        self.step_next_state = ExplorerStep.IMPLEMENT_AND_PROBE
        self.workflow.explorers.wake_all(reconsider_parked=bool(validated_supersede_ids))
        return {
            "exploration_id": eid,
            "provisioned_from_parent_id": chosen_parent,
            "code_workspace_path": str(target_ws),
        }

    async def switch_primary_parent(
        self,
        exploration_id: str,
        primary_parent_id: str,
        reason: str,
        target_metrics: list[MetricTarget] | None = None,
    ) -> dict[str, object]:
        """Re-provision an `exploring` multi-parent checkout onto a different `primary_parent_id`."""
        item = self.workflow.exploration_pool.get(exploration_id.strip())
        try:
            _, chosen_primary = validate_and_select_parent_anchors(
                self.workflow.exploration_pool,
                item.parent_exploration_ids,
                primary_parent_id=primary_parent_id,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        if not item.code_workspace_path:
            raise ToolError(f"Candidate `#{exploration_id.strip()}` has no workspace path.")
        ws = Path(item.code_workspace_path)
        replacement = await asyncio.to_thread(
            WorkspaceReplacement.prepare,
            self.workflow.exploration_pool,
            chosen_primary,
            ws,
        )
        if replacement is None:
            raise ToolError(f"Parent `#{chosen_primary}` has no reconstructible checkout.")
        updates: dict[str, Any] = {"provisioned_from_parent_id": chosen_primary}
        if target_metrics is not None:
            updates["target_metrics"] = target_metrics
        try:
            self.workflow.exploration_pool.update(exploration_id.strip(), updates)
        except DOMAIN_TOOL_ERRORS as error:
            await asyncio.to_thread(replacement.restore)
            raise ToolError(f"Failed to switch primary parent checkout: {error}") from error
        await asyncio.to_thread(replacement.discard)
        return {"switched_to": chosen_primary, "reason": reason.strip()}

    async def submit_exploration_update(
        self,
        exploration_id: str,
        *,
        has_experiment: bool = True,
        required_units: int = 1,
        evaluation_mode: EvaluationMode = "full",
        expected_duration_seconds: int | None = None,
        experiment_spec: str | None = None,
        target_metrics: list[MetricTarget] | None = None,
        probe_command: str | None = None,
        probe_summary: str | None = None,
        parent_notes: list[ParentExplorationNote] | None = None,
        supersede_queued_ids: list[str] | None = None,
        parent_exploration_ids: list[str] | None = None,
        disproof_summary: str | None = None,
        causal_notes: str | None = None,
        mechanism_family: str | None = None,
        external_refs: list[str] | None = None,
        knowledge_refs: list[str] | None = None,
        reusable_contributions: list[str] | None = None,
    ) -> dict[str, object]:
        """Complete `IMPLEMENT_AND_PROBE` by running inline fast-screen, queueing for measurement, or retiring."""
        self.require_tool_submission("submit_exploration_update", allow_multiple=True)
        if self.step_completed_ready:
            raise ToolError("The submission for `implement_and_probe` has already been accepted.")
        self._settled_inline_screen_in_turn = False
        self.step_next_state = None
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        spec_md = (
            (experiment_spec.strip() or None)
            if experiment_spec is not None
            else item.experiment_spec
        )

        normalized_units = self._validate_requested_experiment_units(
            required_units,
            is_baseline=(eid == BASELINE_ID),
            enforce_inventory_bound=bool(has_experiment and self.workflow.has_team_experimenter()),
        )
        updates: dict[str, Any] = {"required_units": normalized_units}
        if expected_duration_seconds is not None and int(expected_duration_seconds) > 0:
            updates["expected_duration_seconds"] = int(expected_duration_seconds)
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
            formatted_notes = "\n".join(
                f"- Parent `#{entry.parent_id.strip().lstrip('#')}`: {entry.note.strip()}"
                for entry in parent_notes
                if entry.parent_id.strip() and entry.note.strip()
            )
            if formatted_notes and formatted_notes not in "\n".join(note_parts):
                note_parts.append(formatted_notes)
        if causal_notes is not None or parent_notes:
            updates["causal_notes"] = "\n\n".join(note_parts).strip()
        if mechanism_family is not None:
            updates["mechanism_family"] = " ".join(mechanism_family.split())[:120]
        if external_refs is not None:
            try:
                updates["external_refs"] = _normalize_and_validate_external_refs(
                    external_refs,
                    is_baseline=(eid == BASELINE_ID),
                    literature_dir=self.workflow.shared_cache.literature_dir,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        if knowledge_refs is not None:
            updates["knowledge_refs"] = [
                " ".join(r.split()) for r in knowledge_refs if str(r).strip()
            ]
        if reusable_contributions is not None:
            updates["reusable_contributions"] = [
                " ".join(entry.split()) for entry in reusable_contributions if str(entry).strip()
            ]
        if parent_exploration_ids is not None and eid != BASELINE_ID:
            try:
                updated_parents, _ = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
            pool_items_now = self.workflow.exploration_pool.list()
            items_by_id = {
                item_id: existing_item
                for existing_item in pool_items_now
                if (item_id := (existing_item.exploration_id or "").strip())
            }
            if is_multi_parent_synthesis(updated_parents, items_by_id):
                self._enforce_synthesis_cadence_guard(
                    updated_parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    superseded_queued_ids=_clean_supersede_ids(
                        supersede_queued_ids,
                        exclude_eid=eid,
                    ),
                    exclude_exploration_id=eid,
                    check_cadence_limits=not is_multi_parent_synthesis(
                        item.parent_exploration_ids,
                        items_by_id,
                    ),
                )
            updates["parent_exploration_ids"] = updated_parents
        current_fp: str | None = None
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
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
        matches_verified_checkout = bool(
            item.verified_workspace_fingerprint
            and (
                current_fp == item.verified_workspace_fingerprint
                if item.code_workspace_path
                else True
            )
        )
        if experiment_spec is not None or spec_md:
            updates["experiment_spec"] = spec_md

        if not has_experiment and disproof_summary and eid != BASELINE_ID:
            reason_text = disproof_summary.strip()
            self.workflow.exploration_pool.update(eid, updates)
            if supersede_queued_ids:
                await self._retire_superseded_queued_items(
                    _clean_supersede_ids(supersede_queued_ids, exclude_eid=eid),
                    superseded_by_id=eid,
                )
            updated_item = self.workflow.exploration_pool.get(eid)
            if self.bound_slot is not None:
                await self.workflow.explorers.settle_retired_candidate(
                    self.bound_slot,
                    updated_item,
                    reason=reason_text,
                )
                retired_item = self.workflow.exploration_pool.get(eid)
                next_step = (
                    ExplorerStep.STUDY_PRIMARY
                    if self.workflow.explorers.should_route_slot_to_impasse_study(
                        self.bound_slot,
                        newly_settled_item=retired_item,
                    )
                    else ExplorerStep.SELECT_DIRECTION
                )
            else:
                self.workflow.exploration_pool.update(
                    eid,
                    status="retired",
                    branch_stop_reason=reason_text,
                    analysis_summary=reason_text,
                )
                self.workflow.notify_knowledge_curation_progress()
                self.workflow.explorers.wake_all()
                next_step = ExplorerStep.SELECT_DIRECTION
            self._settled_inline_screen_in_turn = False
            self.step_next_state = next_step
            self.step_completed_ready = True
            return {"exploration_id": eid, "status": "retired", "next_step": str(next_step)}

        item_for_validation = item.model_copy(
            update={
                key: value for key, value in updates.items() if key in ExplorationItem.model_fields
            }
        )
        try:
            self.workflow.validate_exploration_submission(
                item_for_validation,
                record_markdown=record_markdown(item_for_validation),
                experiment_spec=spec_md if has_experiment else None,
                evaluation_mode=evaluation_mode if has_experiment else None,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error

        if supersede_queued_ids:
            await self._retire_superseded_queued_items(
                _clean_supersede_ids(supersede_queued_ids, exclude_eid=eid),
                superseded_by_id=eid,
            )
        has_unarchived_attempt = bool(
            item.status == "exploring"
            and not item.cleanup_pending
            and (
                item.experiment_result is not None
                or item.measurements
                or item.experiment_duration_seconds is not None
                or item.experiment_summary is not None
            )
        )
        if has_experiment and self.workflow.has_team_experimenter():
            is_canon_mode = is_canonical_evaluation_mode(evaluation_mode)
            has_verified_screen_for_current_fp = bool(
                has_unarchived_attempt
                and matches_verified_checkout
                and any(m.status != "failed" and m.value is not None for m in item.measurements)
            )
            archive_mode: Literal["retry", "advance"] | None = (
                ("advance" if (is_canon_mode and has_verified_screen_for_current_fp) else "retry")
                if has_unarchived_attempt
                else None
            )
            updates["status"] = "queued_for_experiment"
            updates["estimated_seconds"] = None
            try:
                self.workflow.exploration_pool.update(
                    eid,
                    updates,
                    reset_experiment=archive_mode,
                )
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error
            self.workflow.experiments.enqueue_experiment(eid, evaluation_mode=evaluation_mode)
            self._settled_inline_screen_in_turn = False
            self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            self.step_completed_ready = True
            return {"exploration_id": eid, "status": "queued_for_experiment"}

        if (
            self.workflow.has_team_experimenter()
            and (
                has_unarchived_attempt
                or item.verified_workspace_fingerprint is not None
                or self._inline_screen_rounds_in_turn > 0
            )
            and not matches_verified_checkout
        ):
            raise ToolError(
                "Workspace files were modified after the last measurement "
                f"(`current={current_fp}`, `verified={item.verified_workspace_fingerprint}`). "
                "Re-evaluate the modified checkout (`has_experiment=True`), revert unmeasured "
                "edits to match the verified checkout, or pass `disproof_summary=...` to retire."
            )

        self.workflow.exploration_pool.update(eid, updates)
        self._settled_inline_screen_in_turn = False
        self.step_next_state = ExplorerStep.CONCLUDE_EXPLORATION
        self.step_completed_ready = True
        return {"exploration_id": eid, "status": item.status}

    async def submit_next_action(
        self,
        exploration_id: str,
        action: NextAction,
        analysis_summary: str,
        *,
        adopted_conditions: list[str] | None = None,
        publish: bool = False,
        causal_notes: str = "",
        experiment_spec: str | None = None,
        queue_full_directly: bool = False,
        required_units: int | None = None,
        expected_duration_seconds: int | None = None,
        target_metrics: list[MetricTarget] | None = None,
        knowledge_refs: list[str] | None = None,
        reusable_contributions: list[str] | None = None,
        orthogonal_parallel_tracks: int | None = None,
    ) -> dict[str, object]:
        """Complete `CONCLUDE_EXPLORATION` by advancing evaluation tier, requesting blind promotion, or retiring."""
        self.require_tool_submission("submit_next_action")
        slot = self.bound_slot
        assert slot is not None
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        clean_adopted = [c.strip() for c in (adopted_conditions or []) if c.strip()]
        clean_kb_refs = (
            [" ".join(entry.split()) for entry in knowledge_refs if str(entry).strip()]
            if knowledge_refs is not None
            else None
        )
        clean_reusable = (
            tuple(" ".join(entry.split()) for entry in reusable_contributions if str(entry).strip())
            if reusable_contributions is not None
            else None
        )
        clean_causal = causal_notes.strip()
        spec_md = (
            (experiment_spec.strip() or None)
            if experiment_spec is not None
            else item.experiment_spec
        )
        conclusion_preview = record_markdown(
            item.model_copy(
                update={
                    "analysis_summary": analysis_summary.strip() or item.analysis_summary,
                    "causal_notes": clean_causal or item.causal_notes,
                    "adopted_conditions": clean_adopted,
                    **({"knowledge_refs": clean_kb_refs} if clean_kb_refs is not None else {}),
                }
            )
        )

        try:
            await asyncio.to_thread(
                self.workflow.validate_conclusion_submission,
                item,
                action=action,
                analysis_summary=analysis_summary.strip(),
                adopted_conditions=clean_adopted,
                publish=bool(publish or action == "finish"),
                conclusion_markdown=conclusion_preview,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error

        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = max(
                self.workflow.checkpoint.suggested_orthogonal_tracks,
                int(orthogonal_parallel_tracks),
            )

        pre_updates: dict[str, Any] = {}
        if clean_kb_refs is not None:
            pre_updates["knowledge_refs"] = clean_kb_refs
        if clean_reusable is not None:
            pre_updates["reusable_contributions"] = list(clean_reusable)
        if clean_causal:
            pre_updates["causal_notes"] = clean_causal
        if experiment_spec is not None:
            pre_updates["experiment_spec"] = spec_md
        continuing = action in ("retry_experiment", "advance_experiment") and not publish
        direct_full_queue = bool(
            continuing
            and action == "advance_experiment"
            and queue_full_directly
            and eid != BASELINE_ID
            and self.workflow.has_team_experimenter()
        )
        if direct_full_queue:
            pre_updates["required_units"] = self._validate_requested_experiment_units(
                required_units
                if required_units is not None and required_units >= 1
                else item.required_units,
                is_baseline=False,
                enforce_inventory_bound=True,
            )
            if expected_duration_seconds is not None and int(expected_duration_seconds) > 0:
                pre_updates["expected_duration_seconds"] = int(expected_duration_seconds)
            if target_metrics is not None:
                pre_updates["target_metrics"] = target_metrics
            if spec_md:
                pre_updates["experiment_spec"] = spec_md
            expected_fp = (
                item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint
            )
            fingerprint = (
                await asyncio.to_thread(
                    compute_workspace_fingerprint, Path(item.code_workspace_path)
                )
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
                else None
            )
            if not fingerprint or not expected_fp or fingerprint != expected_fp:
                raise ToolError(
                    "Direct full promotion (`queue_full_directly=True`) requires the measured "
                    "checkout to remain unchanged. Omit `queue_full_directly` to re-enter "
                    "`IMPLEMENT_AND_PROBE` and probe workspace changes before resubmitting."
                )
            pre_updates["submitted_workspace_fingerprint"] = fingerprint
            if item.verified_workspace_fingerprint == fingerprint:
                pre_updates["verified_workspace_fingerprint"] = fingerprint
            next_item = item.model_copy(update=pre_updates)
            try:
                self.workflow.validate_exploration_submission(
                    next_item,
                    record_markdown=record_markdown(next_item),
                    experiment_spec=spec_md,
                    evaluation_mode="full",
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
            pre_updates["status"] = "queued_for_experiment"

        reset_mode: Literal["retry", "advance"] | None = (
            ("advance" if action == "advance_experiment" else "retry") if continuing else None
        )
        if pre_updates or reset_mode is not None:
            try:
                self.workflow.exploration_pool.update(
                    eid,
                    pre_updates or None,
                    reset_experiment=reset_mode,
                )
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error

        if direct_full_queue:
            slot.feedback = None
            self.workflow.experiments.enqueue_experiment(eid, evaluation_mode="full")
            self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            return {
                "exploration_id": eid,
                "status": "queued_for_experiment",
                "evaluation_mode": "full",
                "next_step": "await_experiment",
            }

        if continuing:
            if (
                eid == BASELINE_ID
                and not self.workflow.checkpoint.target_profile_baseline_calibrated
            ):
                self.workflow.checkpoint.baseline_measured_profile_sha256 = None
            slot.feedback = analysis_summary.strip()
            self.step_next_state = ExplorerStep.IMPLEMENT_AND_PROBE
            return {"exploration_id": eid, "next_step": "implement_and_probe"}

        if publish or action == "finish" or eid == BASELINE_ID:
            if eid == BASELINE_ID:
                self.workflow.refresh_baseline_profile_calibration()
                latest_base = self.workflow.exploration_pool.get(BASELINE_ID)
                has_valid_baseline_eval = any(
                    m.status == "valid" and m.value is not None for m in latest_base.measurements
                ) or any(
                    not rec.checks or all(rec.checks.values())
                    for rec in latest_base.experiment_results
                )
                can_fast_promote = (
                    action != "finish"
                    and not self.workflow.is_greenfield_task()
                    and self.workflow.has_team_experimenter()
                    and bool(latest_base.experimenter_name)
                    and has_valid_baseline_eval
                    and await asyncio.to_thread(
                        self.workflow.is_baseline_workspace_unmodified,
                        latest_base,
                    )
                )
                if can_fast_promote:
                    next_step = await self.workflow.explorers.fast_promote_unmodified_baseline(
                        slot,
                        latest_base,
                        analysis_summary=analysis_summary.strip(),
                        reusable_contributions=clean_reusable,
                    )
                    self.step_next_state = next_step
                    return {
                        "exploration_id": eid,
                        "status": "mature",
                        "next_step": str(next_step),
                    }
            self.workflow.exploration_pool.update(eid, status="pending_confirmation")
            slot.pending_conclusion = PendingConclusionSubmission(
                exploration_id=eid,
                action=action,
                analysis_summary=analysis_summary.strip(),
                adopted_conditions=tuple(clean_adopted),
                publish=True,
                reusable_contributions=clean_reusable,
            )
            self.step_next_state = ExplorerStep.BLIND_CHECK
            return {"exploration_id": eid, "next_step": "blind_check"}

        latest_item = self.workflow.exploration_pool.get(eid)
        await self.workflow.explorers.settle_retired_candidate(
            slot,
            latest_item,
            reason=analysis_summary.strip(),
            continue_as_parent=(action == "continue_exploration"),
            reusable_contributions=clean_reusable,
        )
        retired_item = self.workflow.exploration_pool.get(eid)
        self.step_next_state = (
            ExplorerStep.STUDY_PRIMARY
            if self.workflow.explorers.should_route_slot_to_impasse_study(
                slot,
                newly_settled_item=retired_item,
            )
            else ExplorerStep.SELECT_DIRECTION
        )
        return {"exploration_id": eid, "status": "retired"}

    def _validate_direction_supersede_ids(
        self,
        raw_supersede_ids: Sequence[str] | None,
        *,
        candidate_parents: Sequence[str],
        items_by_id: Mapping[str, ExplorationItem],
    ) -> tuple[str, ...]:
        """Validate unstarted `queued_for_experiment` drafts retired on `submit_exploration_item`."""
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
                raise ToolError(
                    f"`supersede_queued_ids` item `#{sup_id}` does not exist in the exploration pool."
                )
            if sup_item.status != "queued_for_experiment":
                raise ToolError(
                    f"`supersede_queued_ids` item `#{sup_id}` has status `{sup_item.status}`; "
                    "only unstarted `queued_for_experiment` drafts can be superseded."
                )
            sup_parents = {
                clean_p
                for raw_p in sup_item.parent_exploration_ids
                if isinstance(raw_p, str) and (clean_p := raw_p.strip().lstrip("#"))
            }
            if is_merge:
                if not sup_parents or not (sup_parents <= parent_set):
                    sup_txt = "+".join(f"#{p}" for p in sup_item.parent_exploration_ids) or "none"
                    cand_txt = "+".join(f"#{p}" for p in candidate_parents)
                    raise ToolError(
                        f"Multi-parent synthesis ({cand_txt}) cannot supersede queued `#{sup_id}` "
                        f"({sup_txt}) because `#{sup_id}`'s parent set is not covered by ({cand_txt})."
                    )
            elif sup_item.explorer_name != self.agent_name and sup_parents != parent_set:
                raise ToolError(
                    f"Single-parent submission cannot supersede peer queued item `#{sup_id}` "
                    f"owned by `{sup_item.explorer_name}`."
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
        """Enforce multi-parent subset-coverage, `<=2` concurrent merge, and `>2` non-merge spacing invariants."""
        excluded_ids = set(superseded_queued_ids)
        if exclude_exploration_id:
            excluded_ids.add(exclude_exploration_id.strip().lstrip("#"))
        filtered_items = [
            item for item in pool_items if (item.exploration_id or "").strip() not in excluded_ids
        ]
        candidate_parent_set = set(parents)
        cand_txt = "+".join(f"#{p}" for p in parents)
        for existing in filtered_items:
            existing_id = (existing.exploration_id or "").strip()
            if (
                not existing_id
                or existing_id == BASELINE_ID
                or existing.status not in (*ACTIVE_EXPLORATION_STATUSES, "mature")
            ):
                continue
            existing_parents = tuple(
                dict.fromkeys(
                    clean_p
                    for raw_p in existing.parent_exploration_ids
                    if isinstance(raw_p, str) and (clean_p := raw_p.strip().lstrip("#"))
                )
            )
            if not is_multi_parent_synthesis(existing_parents, items_by_id):
                continue
            if candidate_parent_set <= set(existing_parents):
                existing_txt = "+".join(f"#{p}" for p in existing_parents)
                raise ToolError(
                    f"Multi-parent synthesis ({cand_txt}) is already covered by `#{existing_id}` "
                    f"({existing_txt}, status=`{existing.status}`). {_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
                )

        if not check_cadence_limits:
            return
        policy = self.workflow.effective_exploration_policy()
        max_merges = policy.max_inflight_syntheses
        min_spacing = policy.min_non_merge_nodes_between_syntheses
        cadence = summarize_synthesis_cadence(
            filtered_items,
            max_inflight_merges=max_merges,
            min_non_merge_spacing=min_spacing,
        )
        if max_merges == 0:
            raise ToolError(
                "Multi-parent synthesis is currently paused for this session "
                f"(`max_inflight_syntheses=0`). {_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
            )
        active_tags = ", ".join(
            f"`#{mid}` ({'+'.join('#' + p for p in mparents)}, `{mstatus}`)"
            for mid, mparents, mstatus in cadence.active_merges
        )
        if cadence.active_merge_count >= max_merges:
            raise ToolError(
                f"Search-tree synthesis cap reached: {cadence.active_merge_count}/{max_merges} "
                f"multi-parent merges are already in flight ({active_tags}). "
                f"{_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
            )
        if (
            min_spacing > 0
            and cadence.last_merge_id is not None
            and cadence.non_merge_nodes_since_last_merge < min_spacing
        ):
            active_clause = f"; active merges: {active_tags}" if active_tags else ""
            raise ToolError(
                f"Search-tree synthesis spacing requires at least {min_spacing} non-merge "
                f"exploration node(s) between consecutive multi-parent merges, but only "
                f"{cadence.non_merge_nodes_since_last_merge} non-merge node(s) have opened since "
                f"merge `#{cadence.last_merge_id}`{active_clause}. {_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
            )

    def _validate_requested_experiment_units(
        self,
        requested_units: int,
        *,
        is_baseline: bool,
        enforce_inventory_bound: bool,
    ) -> int:
        """Normalize `required_units >= 1`."""
        _ = is_baseline, enforce_inventory_bound
        return max(1, int(requested_units))

    async def _retire_superseded_queued_items(
        self,
        supersede_ids: Sequence[str],
        *,
        superseded_by_id: str,
    ) -> None:
        """Retire unstarted `queued_for_experiment` items superseded by `#superseded_by_id`."""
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

        tools = [
            register_agent_tool(self.complete_environment_study),
            register_agent_tool(self.list_experiment_queue),
            register_agent_tool(self.submit_result),
            register_agent_tool(self.schedule_checkin),
            register_agent_tool(self.return_experiment),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def reset_turn_tracking(self) -> None:
        """Reset per-turn progress flags before starting a `RUN_EXPERIMENT` turn."""
        self.made_progress_in_turn = False

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose queued/active evaluation candidate IDs for usage attribution."""
        queue = self.workflow.experiments.fifo_queue
        return (queue[0],) if queue else ()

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
        entries = self.workflow.experiments.list_queue()
        return {
            "count": len(entries),
            "queue": entries,
            "worker_dir": str(self.workflow.experiments.worker_dir(self.agent_name)),
            "peers": self.workflow.experiments.peer_worker_dirs(self.agent_name),
        }

    async def submit_result(
        self,
        result: ExperimentResultRecord | None = None,
        results: list[ExperimentResultRecord] | None = None,
    ) -> dict[str, object]:
        """Submit one or a batch of pure objective `ExperimentResultRecord` entries and wake Explorers immediately.

        Pass either `result={...}` for a single candidate or `results=[{...}, ...]` for a batch.
        Use `label` to distinguish protocol slices or faster harnesses (re-running `#0` under the
        same `label` when needed for fair comparison). Never decides promotion; every submitted
        candidate wakes its Explorer immediately.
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
            try:
                outcome = await asyncio.to_thread(
                    self.workflow.experiments.record_result,
                    entry,
                    experimenter_name=self.agent_name,
                    experimenter_model=self.agent_runtime.agent_config.model,
                )
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error
            settled.append(outcome)
        self.made_progress_in_turn = True
        return {"submitted": len(settled), "results": settled}

    async def schedule_checkin(
        self,
        wake_after_seconds: float,
        note: str = "",
    ) -> dict[str, object]:
        """Schedule a simple check-in timer to inspect running background jobs (`<= 0` clears timer and sleeps at $0)."""
        self.require_tool_submission("schedule_checkin", allow_multiple=True)
        return self.workflow.experiments.schedule_checkin(
            self.agent_name,
            wake_after_seconds=wake_after_seconds,
            note=note,
        )

    async def return_experiment(
        self,
        exploration_id: str,
        reason: str,
    ) -> dict[str, object]:
        """Return a crashing or unrunnable candidate (including greenfield `#0`) to its Explorer for fixing."""
        self.require_tool_submission("return_experiment", allow_multiple=True)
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


# ------------------------------------------------------------------
# Shared landmark persistence and filesystem slug helpers
# ------------------------------------------------------------------


def persist_discovered_reference_landmarks(
    session_directory: Path,
    landmarks: Sequence[DiscoveredReferenceLandmark | ReferenceLandmark] | None,
    superseded_labels: Sequence[str] | None = None,
    *,
    no_external_benchmarks: bool | None = None,
) -> tuple[Path, int]:
    """Atomically merge and persist `STUDY_PRIMARY` landmarks via single-owner `write_discovered_landmarks`."""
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


def slugify_workspace_label(name: str) -> str:
    """Convert an exploration `name` into a clean filesystem directory suffix."""
    chars = [ch if ch.isalnum() else "-" for ch in name.strip()]
    collapsed = "-".join(part for part in "".join(chars).split("-") if part)
    return (collapsed[:48] or "node").strip("-")
