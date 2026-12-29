# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents (`CoordinatorAgent`, `ExplorerAgent`, `ExperimenterAgent`) and step-gated MCP tools."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.evaluation.ladder import DeterministicEvalContract
from forersi.workflow_runtimes.evaluation.metrics import compute_ancestors_map
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExecutionMode,
    ExperimentMetricResult,
    ExperimentReportSubmission,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationNameInput,
    ExplorationSubmission,
    is_multi_parent_synthesis,
    normalize_external_reference,
    record_markdown,
    summarize_synthesis_cadence,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.exploration_pool.lineage_queries import (
    transitive_non_baseline_ancestors,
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
from .experiment_timing import (
    has_overlapping_active_runner,
    resolve_tracked_lease_duration_targets,
    settle_lease_standby_wait,
)
from .lease_teardown import (
    InterruptedLeaseDisposition,
    find_units_requiring_cleanup_command,
    teardown_experiment_lease,
    verify_and_release_interrupted_lease,
)
from .reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    commit_reference_adoption,
    format_adoption_plan_for_review,
    is_uncalibrated_shell_target_profile,
    plan_reference_adoption,
)
from .state_machine import ExperimenterStep, ExplorerSlot, ExplorerStep, PendingConclusionSubmission

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "CoordinatorAgent",
    "DiscoveredReferenceLandmark",
    "ExperimenterAgent",
    "ExplorerAgent",
    "ParentExplorationNote",
    "ReferenceLandmarkKind",
    "ResourceUnitSpec",
    "RoleQuotaTarget",
    "persist_discovered_reference_landmarks",
]


class ParentExplorationNote(BaseModel):
    """Structured per-parent attribution note avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    parent_id: SingleLineText = Field(description="Parent exploration ID (e.g. `'0'` or `'#2'`).")
    note: RequiredText = Field(
        description="Concrete contribution or delta relative to `parent_id`."
    )


class ResourceUnitSpec(BaseModel):
    """Structured hardware resource unit entry avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    unit_id: RequiredText = Field(
        description="Resource unit identifier (e.g. `'gpu0'`, `'cpu_slot_0'`)."
    )
    description: RequiredText = Field(
        description="Objective hardware or concurrency topology description (never transient node IDs or scores)."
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
    """Normalize `external_refs`, stripping parenthetical notes and rejecting local/bare-`cache/` paths or abstract stubs."""
    cleaned = [" ".join(r.split()) for r in (external_refs or ()) if str(r).strip()]
    if not is_baseline and cleaned:
        normalized: list[str] = []
        invalid: list[str] = []
        for raw_ref in cleaned:
            canonical = normalize_external_reference(raw_ref)
            if canonical is None:
                invalid.append(raw_ref)
            elif canonical not in normalized:
                normalized.append(canonical)
        if invalid:
            raise ValueError(
                f"`external_refs` entries {invalid} are not valid external primary references "
                "(local workspace/session/container paths and bare `cache/` relative paths are "
                "rejected). Pass external URLs (`https://...`), paper IDs (`arxiv:...`, "
                "`doi:...`, `openreview:...`), external repositories (`<org>/<repo>`, "
                "`github.com/...`), or specific `SharedCache` assets under `cache/repos/<name>` "
                "and `cache/literature/<file>` (brief trailing parenthetical notes are stripped "
                "automatically; pass `knowledge/<category>/<slug>.md` in `knowledge_refs=[...]` "
                "instead, or leave `external_refs=[]` when no external source applies)."
            )
        abstract_stubs: list[str] = []
        for ref in normalized:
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
        return normalized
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
    """Calibrated external reference anchor persisted to `<session>/shared/reference_landmarks.json`."""

    model_config = ConfigDict(extra="forbid")
    condition: str = Field(
        default="default",
        description="Evaluation condition matching `#0` (`ExperimentMetricResult.condition`).",
    )


class RoleQuotaTarget(BaseModel):
    """Target concurrency quota for one team role adjusted via `CoordinatorAgent.rebalance_team_quotas`."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["Explorer", "Experimenter", "Checker", "Watchdog", "Knowledge"] = Field(
        description="Team role whose concurrency quota should be adjusted."
    )
    quota: NonNegativeInt = Field(
        description=(
            "Target concurrency quota (`>= 1` for required roles `Explorer` and `Checker`)."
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
                self.rebalance_team_quotas,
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
        """Publish or revise the task declaration via `task_submission` or `submission_file`, persisting `shared/operator_intent.md`."""
        resolved_submission = resolve_coordinator_task_submission(
            task_submission,
            submission_file,
            session_directory=workflow.session_directory,
        )
        roles = resolved_submission.agent_team.roles
        if CoordinatorAgent.role_name in roles:
            raise ToolError(
                "Omit `Coordinator` from `agent_team.roles` (Coordinator uses the entry `--harness`/`--model`)."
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
            "operator_intent_path": str(
                (workflow.session_directory / "shared" / "operator_intent.md").resolve()
            ),
            **workflow.apply_coordinator_knowledge_curation_directive(
                reason=f"coordinator_revision_{revision.revision_number}",
                flush_knowledge_curation=flush_knowledge_curation,
                knowledge_scout_focus=knowledge_scout_focus,
            ),
        }

    async def rebalance_team_quotas(
        self,
        role_quotas: list[RoleQuotaTarget],
        reason: str,
        *,
        operator_override: bool = False,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Rebalance `Explorer`, `Experimenter`, or `Checker` concurrency quotas without interrupting active turns.

        Guided by live physical supply-demand ratios in `Team queueing & supply-demand ledger`
        (`t_explore / t_eval`, hardware utilization, `queued / free_units`, `pending_check_count`,
        0-token contract state, and Explorer wait share). Enforces physical-cycle hysteresis
        cooldown (`max(t_explore, t_eval, 60s)`) and graceful draining on shrink so in-flight
        exploration nodes and active hardware leases finish with intact KV context. Pass
        `operator_override=True` only when the human operator explicitly requested an immediate
        concurrency change in chat.
        """
        quota_map: dict[str, int] = {str(entry.role): int(entry.quota) for entry in role_quotas}
        return await workflow.apply_coordinator_team_ratio_rebalance(
            quota_map,
            reason=reason,
            operator_override=operator_override,
        )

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
        intent_path = (workflow.session_directory / "shared" / "operator_intent.md").resolve()
        relayed = workflow.notify_operator_direction_queued(
            f"New direction recorded in `{intent_path}`: {cleaned}",
            sender=self.get_full_name(),
        )
        return {
            "queued_direction": cleaned,
            "pending_count": len(workflow.checkpoint.requested_directions),
            "relayed_to": relayed,
        }

    async def relay_experiment_result(
        self,
        exploration_id: str,
        report_submission: ExperimentReportSubmission,
        report_markdown: str | None = None,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Relay an externally executed `ExperimentReportSubmission` when `Experimenter` is omitted."""
        item = workflow.exploration_pool.get(exploration_id.strip())
        eid = item.exploration_id or exploration_id.strip()
        item_dir = workflow.exploration_pool.item_directory(eid, item.name)
        if report_markdown and report_markdown.strip():
            write_private_text(
                item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
                report_markdown.strip() + "\n",
            )
        write_private_text(
            item_dir / EXPERIMENT_REPORT_FILENAME,
            report_submission.model_dump_json(indent=2) + "\n",
        )
        try:
            await workflow.experiments.publish_report_from_disk_async(
                eid,
                experimenter_name="coordinator",
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        return {"settled_experiment_id": eid}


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
        if not continue_study and is_uncalibrated_shell_target_profile(
            self.workflow.target_profile_path
        ):
            raise ToolError(
                f"`{self.workflow.target_profile_path}` still contains only the uncalibrated "
                "adopted-baseline placeholder stub (or headings without calibrated findings). "
                "Replace the placeholder line with verified bottleneck shares, hard bounds, and "
                "testable hypotheses before calling `complete_primary_study(continue_study=False)`."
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
        if self.workflow.runbook_path.is_file():
            self.workflow.experiments.runbook_ready = True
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
            self.workflow.shared_directory,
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
            ancestors_by_id = compute_ancestors_map(pool_items_now)
            if supersede_queued_ids:
                validated_supersede_ids = self._validate_direction_supersede_ids(
                    supersede_queued_ids,
                    candidate_parents=parents,
                    items_by_id=items_by_id,
                    ancestors_by_id=ancestors_by_id,
                )
            if is_multi_parent_synthesis(parents, items_by_id):
                auto_superseded = self._find_covered_queued_subset_merges(
                    parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    ancestors_by_id=ancestors_by_id,
                    already_superseded=validated_supersede_ids,
                )
                if auto_superseded:
                    validated_supersede_ids = tuple(
                        dict.fromkeys((*validated_supersede_ids, *auto_superseded))
                    )
                self._enforce_synthesis_cadence_guard(
                    parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    ancestors_by_id=ancestors_by_id,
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
                self.workflow.shared_directory,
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
        validated_supersede_ids: tuple[str, ...] = ()
        if not has_experiment and disproof_summary and eid != BASELINE_ID and supersede_queued_ids:
            raise ToolError(
                "Cannot pass `supersede_queued_ids` when retiring a candidate via `disproof_summary`."
            )
        effective_parents = item.parent_exploration_ids
        if parent_exploration_ids is not None and eid != BASELINE_ID:
            try:
                updated_parents, _ = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
            effective_parents = updated_parents
            updates["parent_exploration_ids"] = updated_parents

        if eid != BASELINE_ID and not (not has_experiment and disproof_summary):
            pool_items_now = self.workflow.exploration_pool.list()
            items_by_id = {
                item_id: existing_item
                for existing_item in pool_items_now
                if (item_id := (existing_item.exploration_id or "").strip())
            }
            ancestors_by_id = compute_ancestors_map(pool_items_now)
            cleaned_explicit_sup = _clean_supersede_ids(supersede_queued_ids, exclude_eid=eid)
            if cleaned_explicit_sup:
                validated_supersede_ids = self._validate_direction_supersede_ids(
                    cleaned_explicit_sup,
                    candidate_parents=effective_parents,
                    items_by_id=items_by_id,
                    ancestors_by_id=ancestors_by_id,
                )
            if is_multi_parent_synthesis(effective_parents, items_by_id):
                auto_superseded = tuple(
                    sid
                    for sid in self._find_covered_queued_subset_merges(
                        effective_parents,
                        pool_items=pool_items_now,
                        items_by_id=items_by_id,
                        ancestors_by_id=ancestors_by_id,
                        already_superseded=validated_supersede_ids,
                    )
                    if sid != eid
                )
                if auto_superseded:
                    validated_supersede_ids = tuple(
                        dict.fromkeys((*validated_supersede_ids, *auto_superseded))
                    )
                if parent_exploration_ids is not None:
                    self._enforce_synthesis_cadence_guard(
                        effective_parents,
                        pool_items=pool_items_now,
                        items_by_id=items_by_id,
                        ancestors_by_id=ancestors_by_id,
                        superseded_queued_ids=validated_supersede_ids,
                        exclude_exploration_id=eid,
                        check_cadence_limits=not is_multi_parent_synthesis(
                            item.parent_exploration_ids,
                            items_by_id,
                        ),
                    )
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

        if validated_supersede_ids:
            await self._retire_superseded_queued_items(
                validated_supersede_ids,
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
            is_canon_mode = is_canonical_evaluation_mode(
                evaluation_mode,
                self.workflow.experiments.deterministic.contract,
            )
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
            if (
                is_canon_mode
                and not matches_verified_checkout
                and self._inline_screen_rounds_in_turn > 0
                and item.prior_stage_evaluations
            ):
                updates["prior_stage_evaluations"] = []
            if (
                eid != BASELINE_ID
                and not is_canon_mode
                and self.workflow.experiments.deterministic.can_run_inline_fast_screen(
                    eid,
                    evaluation_mode=evaluation_mode,
                    required_units=normalized_units,
                )
            ):
                if self._inline_screen_rounds_in_turn >= 4:
                    raise ToolError(
                        "All 4 inline fast-screen rounds for this turn have been used. Promote "
                        "an unchanged winning checkout directly to formal evaluation in this same "
                        "turn via `submit_exploration_update(..., evaluation_mode='full')`, retire "
                        "a disproved route via `submit_exploration_update(..., has_experiment=False, "
                        "disproof_summary=...)`, or pass `has_experiment=False` to conclude."
                    )
                inline_updates = {
                    **updates,
                    "status": "queued_for_experiment",
                    "estimated_seconds": None,
                }
                try:
                    self.workflow.exploration_pool.update(
                        eid,
                        inline_updates,
                        reset_experiment=archive_mode,
                    )
                    inline_outcome = (
                        await self.workflow.experiments.deterministic.execute_inline_fast_screen(
                            eid,
                            explorer_name=self.agent_name,
                            evaluation_mode=evaluation_mode,
                            required_units=normalized_units,
                            rounds_used_after=self._inline_screen_rounds_in_turn + 1,
                            max_rounds_in_turn=4,
                        )
                    )
                except DOMAIN_TOOL_ERRORS as error:
                    raise ToolError(str(error)) from error
                if inline_outcome is not None:
                    self._inline_screen_rounds_in_turn += 1
                    is_bounced = bool(inline_outcome.get("bounced"))
                    self._settled_inline_screen_in_turn = not is_bounced
                    self.step_next_state = None if is_bounced else ExplorerStep.CONCLUDE_EXPLORATION
                    self.step_completed_ready = False
                    return inline_outcome
                cur_item_after_inline = self.workflow.exploration_pool.get(eid)
                cur_lease_after_inline = self.workflow.experiments.active_leases.get(eid)
                if (
                    cur_item_after_inline.status == "experimenting"
                    and cur_lease_after_inline is not None
                    and cur_lease_after_inline.interrupted
                ):
                    self._settled_inline_screen_in_turn = False
                    self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
                    self.step_completed_ready = True
                    return {
                        "exploration_id": eid,
                        "status": "experimenting",
                        "lease_cleanup_pending": cur_lease_after_inline.last_cleanup_status,
                    }
                if cur_item_after_inline.status == "queued_for_experiment":
                    self.workflow.experiments.enqueue_experiment(
                        eid,
                        evaluation_mode=evaluation_mode,
                    )
                    self._settled_inline_screen_in_turn = False
                    self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
                    self.step_completed_ready = True
                    return {"exploration_id": eid, "status": "queued_for_experiment"}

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
        target_evaluation_mode: str | None = None,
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
            and (
                queue_full_directly
                or bool(target_evaluation_mode and target_evaluation_mode.strip())
            )
            and eid != BASELINE_ID
            and self.workflow.has_team_experimenter()
        )
        direct_target_mode = (
            target_evaluation_mode.strip()
            if (target_evaluation_mode and target_evaluation_mode.strip())
            else "full"
        )
        if direct_full_queue:
            contract = self.workflow.experiments.deterministic.contract
            if (
                direct_target_mode.lower() not in ("full", "canonical", "screen")
                and contract is not None
                and contract.resolve_rung(direct_target_mode) is None
            ):
                available_rungs = ", ".join(f"`{r.rung_id}`" for r in contract.ladder.rungs)
                raise ToolError(
                    f"Unknown `target_evaluation_mode={direct_target_mode!r}`; registered "
                    f"`EvaluationLadder` rungs: {available_rungs}."
                )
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
                    "Direct promotion (`queue_full_directly=True` / `target_evaluation_mode`) "
                    "requires the measured checkout to remain unchanged. Omit it to re-enter "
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
                    evaluation_mode=direct_target_mode,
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
            self.workflow.experiments.enqueue_experiment(eid, evaluation_mode=direct_target_mode)
            self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            return {
                "exploration_id": eid,
                "status": "queued_for_experiment",
                "evaluation_mode": direct_target_mode,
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
                can_fast_promote = (
                    action != "finish"
                    and self.workflow.has_team_experimenter()
                    and bool(latest_base.experimenter_name)
                    and any(
                        m.status == "valid" and m.value is not None
                        for m in latest_base.measurements
                    )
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
        ancestors_by_id: Mapping[str, frozenset[str]] | None = None,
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
        anc_map = (
            ancestors_by_id
            if ancestors_by_id is not None
            else compute_ancestors_map(tuple(items_by_id.values()))
        )
        cand_closure = (
            transitive_non_baseline_ancestors(candidate_parents, anc_map)
            if is_merge
            else frozenset()
        )
        for sup_id in cleaned_ids:
            if sup_id == BASELINE_ID:
                raise ToolError("Baseline `#0` cannot be superseded via `supersede_queued_ids`.")
            sup_item = items_by_id.get(sup_id)
            if sup_item is None:
                raise ToolError(
                    f"`supersede_queued_ids` item `#{sup_id}` does not exist in the exploration pool."
                )
            if (
                sup_item.status != "queued_for_experiment"
                or sup_id in self.workflow.experiments.active_leases
            ):
                raise ToolError(
                    f"`supersede_queued_ids` item `#{sup_id}` has status `{sup_item.status}` "
                    "(or an active hardware lease); only unstarted `queued_for_experiment` drafts "
                    "without an active lease can be superseded."
                )
            sup_parents = {
                clean_p
                for raw_p in sup_item.parent_exploration_ids
                if isinstance(raw_p, str) and (clean_p := raw_p.strip().lstrip("#"))
            }
            if is_merge:
                sup_closure = transitive_non_baseline_ancestors(tuple(sup_parents), anc_map)
                if not sup_closure or not (sup_closure <= cand_closure):
                    sup_txt = "+".join(f"#{p}" for p in sup_item.parent_exploration_ids) or "none"
                    cand_txt = "+".join(f"#{p}" for p in candidate_parents)
                    raise ToolError(
                        f"Multi-parent synthesis ({cand_txt}) cannot supersede queued `#{sup_id}` "
                        f"({sup_txt}) because `#{sup_id}`'s parent lineage is not covered by ({cand_txt})."
                    )
            elif sup_item.explorer_name != self.agent_name and sup_parents != parent_set:
                raise ToolError(
                    f"Single-parent submission cannot supersede peer queued item `#{sup_id}` "
                    f"owned by `{sup_item.explorer_name}`."
                )
        return cleaned_ids

    def _find_covered_queued_subset_merges(
        self,
        parents: Sequence[str],
        *,
        pool_items: Sequence[ExplorationItem],
        items_by_id: Mapping[str, ExplorationItem],
        ancestors_by_id: Mapping[str, frozenset[str]] | None = None,
        already_superseded: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Auto-select unstarted `queued_for_experiment` subset merges strictly covered by this superset."""
        anc_map = (
            ancestors_by_id if ancestors_by_id is not None else compute_ancestors_map(pool_items)
        )
        cand_closure = transitive_non_baseline_ancestors(parents, anc_map)
        if not cand_closure:
            return ()
        skip = set(already_superseded)
        auto_ids: list[str] = []
        for existing in pool_items:
            eid = (existing.exploration_id or "").strip()
            if (
                not eid
                or eid == BASELINE_ID
                or eid in skip
                or existing.status != "queued_for_experiment"
                or eid in self.workflow.experiments.active_leases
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
            existing_closure = transitive_non_baseline_ancestors(existing_parents, anc_map)
            if existing_closure and existing_closure < cand_closure:
                auto_ids.append(eid)
        return tuple(auto_ids)

    def _enforce_synthesis_cadence_guard(
        self,
        parents: Sequence[str],
        *,
        pool_items: Sequence[ExplorationItem],
        items_by_id: Mapping[str, ExplorationItem],
        ancestors_by_id: Mapping[str, frozenset[str]] | None = None,
        superseded_queued_ids: Sequence[str] = (),
        exclude_exploration_id: str | None = None,
        check_cadence_limits: bool = True,
    ) -> None:
        """Enforce transitive multi-parent subset-coverage, `<=2` concurrent merge, and `>2` non-merge spacing invariants."""
        anc_map = (
            ancestors_by_id if ancestors_by_id is not None else compute_ancestors_map(pool_items)
        )
        clean_parents = tuple(
            dict.fromkeys(p.strip().lstrip("#") for p in parents if p and p.strip().lstrip("#"))
        )
        cand_txt = "+".join(f"#{p}" for p in clean_parents)

        # Reject redundant ancestor pairs in the parent list itself (e.g. `#5 + #1` when `#1` is already an ancestor of `#5`).
        for pid in clean_parents:
            if pid == BASELINE_ID:
                continue
            for other_pid in clean_parents:
                if other_pid in (pid, BASELINE_ID):
                    continue
                if pid in anc_map.get(other_pid, ()):
                    raise ToolError(
                        f"Multi-parent synthesis ({cand_txt}) lists redundant ancestor `#{pid}`, "
                        f"which is already inherited through `#{other_pid}`. Drop `#{pid}` or "
                        "anchor cleanly on non-overlapping branches."
                    )

        excluded_ids = set(superseded_queued_ids)
        if exclude_exploration_id:
            excluded_ids.add(exclude_exploration_id.strip().lstrip("#"))
        filtered_items = [
            item for item in pool_items if (item.exploration_id or "").strip() not in excluded_ids
        ]
        candidate_closure = transitive_non_baseline_ancestors(clean_parents, anc_map)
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
            existing_closure = transitive_non_baseline_ancestors(existing_parents, anc_map)
            if candidate_closure and candidate_closure <= existing_closure:
                existing_txt = "+".join(f"#{p}" for p in existing_parents)
                raise ToolError(
                    f"Multi-parent synthesis ({cand_txt}) is already transitively covered by "
                    f"`#{existing_id}` ({existing_txt}, status=`{existing.status}`). "
                    f"{_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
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
        """Normalize `required_units >= 1` and reject requests exceeding total logical evaluation units."""
        normalized = max(1, int(requested_units))
        if not self.workflow.has_team_experimenter():
            return normalized
        unit_inventory = dict(self.workflow.experiments.resource_units)
        total_units = len(unit_inventory)
        rev = self.workflow.task.current_task
        has_explicit_revision_units = bool(
            rev is not None and rev.task_submission.constraints.resources.experiment_resources.units
        )
        inventory_settled = (
            self.workflow.experiments.runbook_ready
            or has_explicit_revision_units
            or list(unit_inventory) != ["default"]
        )
        if (
            (enforce_inventory_bound or inventory_settled)
            and (not is_baseline or inventory_settled)
            and total_units >= 1
            and normalized > total_units
        ):
            raise ToolError(
                f"`required_units={normalized}` exceeds this session's total logical evaluation "
                f"units (`total_units={total_units}`, configured `experiment_resources.units`: "
                f"{unit_inventory}). Each logical unit represents an assignable evaluation slot "
                "(which may already bundle multiple accelerators or hosts); pass `required_units` "
                f"between 1 and {total_units}."
            )
        return normalized

    async def _retire_superseded_queued_items(
        self,
        supersede_ids: Sequence[str],
        *,
        superseded_by_id: str,
    ) -> None:
        """Retire unstarted, unleased `queued_for_experiment` items superseded by `#superseded_by_id`."""
        retired_any = False
        for sup_id in supersede_ids:
            if not sup_id or sup_id in (superseded_by_id, BASELINE_ID):
                continue
            with suppress(FileNotFoundError):
                sup_item = self.workflow.exploration_pool.get(sup_id)
                if (
                    sup_item.status == "queued_for_experiment"
                    and sup_id not in self.workflow.experiments.active_leases
                ):
                    self.workflow.experiments.return_queued_item(
                        sup_id,
                        reason=f"Superseded by #{superseded_by_id}",
                        retire=True,
                    )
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
    """Execution-host environment and isolated benchmark measurement owner."""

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
        self.claimed_in_turn: set[str] = set()
        self.settled_in_turn: set[str] = set()
        self.tracked_in_turn: set[str] = set()
        self.completed_infra_ready: bool | None = None
        self.run_turn_started_monotonic: float | None = None

        tools = [
            register_agent_tool(self.complete_environment_study),
            register_agent_tool(self.register_evaluation_contract),
            register_agent_tool(self.claim_experiment),
            register_agent_tool(self.release_experiment_units),
            register_agent_tool(self.set_experiment_capacity),
            register_agent_tool(self.track_experiment),
            register_agent_tool(self.release_interrupted_lease),
            register_agent_tool(self.return_queued_experiment),
            register_agent_tool(self.submit_experiment_report),
            register_agent_tool(self.record_baseline_reference_measurements),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose leased node IDs actively executing on this Experimenter for `agent_states.json` and usage attribution."""
        owned = [
            (eid, lease)
            for eid, lease in self.workflow.experiments.active_leases.items()
            if lease.owner == self.agent_name
        ]
        non_standby = [(eid, lease) for eid, lease in owned if not lease.co_lease_standby]
        candidates = non_standby if non_standby else owned
        executing = tuple(
            eid
            for eid, lease in candidates
            if lease.pid is not None or bool(lease.experiment_commands)
        )
        return executing if executing else tuple(eid for eid, _ in candidates)

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while holding active hardware leases or waiting on busy capacity for queued runs."""
        table = self.workflow.experiments
        if any(lease.owner == self.agent_name for lease in table.active_leases.values()):
            return True
        return bool(table.fifo_queue and table.active_leases)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Surface active persisted hardware leases, live PIDs, free units, and queued items across rotations."""
        table = self.workflow.experiments
        owned = [
            (eid, lease)
            for eid, lease in table.active_leases.items()
            if lease.owner == self.agent_name
        ]
        lines = [
            f"- Experimenter `{self.agent_name}`: owned_leases={len(owned)}, "
            f"free_units={table.free_units()}, queued_items={list(table.fifo_queue)}"
        ]
        for eid, lease in owned:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
                extra_flags = ""
                if lease.interrupted:
                    extra_flags += ", interrupted=True"
                if lease.cleanup_command:
                    extra_flags += f", cleanup_command={lease.cleanup_command!r}"
                if lease.last_cleanup_status:
                    extra_flags += f", last_cleanup_status={lease.last_cleanup_status!r}"
                lines.append(
                    f"- Active lease `#{eid}` (`{item.name}`): units={list(lease.units)}, "
                    f"mode=`{lease.evaluation_mode}`"
                    f"{f', execution_mode=`{lease.execution_mode}`' if lease.execution_mode else ''}, "
                    f"pid={lease.pid}{extra_flags}, "
                    f"estimated_seconds={lease.estimated_seconds}, note={lease.note!r}, "
                    f"artifacts=`{item_dir / 'artifacts'}`, report_json=`{item_dir / EXPERIMENT_REPORT_FILENAME}`"
                )
        return tuple(lines)

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
        """Wake `ExperimentLeaseTable` immediately when an inbox or steer notice arrives."""
        _ = sender
        self.workflow.experiments.notify_queue()

    # ------------------------------------------------------------------
    # Prompt refresh and MCP tool mutations
    # ------------------------------------------------------------------

    async def complete_environment_study(
        self,
        resource_units: list[ResourceUnitSpec] | None = None,
        summary: str = "",
        *,
        infra_ready: bool | None = None,
        evaluation_contract: DeterministicEvalContract | None = None,
        clear_evaluation_contract: bool = False,
    ) -> dict[str, object]:
        """Complete `STUDY_ENVIRONMENT` after writing `shared/experiment_runbook.md`.

        Pass `evaluation_contract` whenever the task's `EvaluationLadder` (`ladder={"rungs": [...]}`)
        runs via parameterized `shared/` commands consuming host-injected `FRSI_*` env vars
        (`FRSI_SESSION_DIR`, `FRSI_SHARED_DIR`, `FRSI_ITEM_DIR`, `FRSI_ARTIFACTS_DIR`,
        `FRSI_REPORT_JSON`, `FRSI_MILESTONES_FILE`, `FRSI_WORKSPACE`, `FRSI_PARENT_WORKSPACE`,
        `FRSI_RESIDENT_TOPOLOGY`, `FRSI_EXPECTED_EXECUTION_MODE`, `FRSI_TOPOLOGY_KEY`,
        `FRSI_EXPLORATION_ID`, `FRSI_EVALUATION_MODE`, `FRSI_EVALUATION_RUNG`,
        `FRSI_EVALUATION_SCOPE`, `FRSI_LEASED_UNITS`, and `FRSI_UNIT_COUNT`, or `{workspace}` /
        `{units}` / `{report_json}` placeholders) and atomically writing `ExperimentReportSubmission`
        JSON to the file path `$FRSI_REPORT_JSON`, so the runtime's 0-token
        `DeterministicEvalScheduler` and read-only integrity guard execute routine batches without
        waking LLM turns (or pass `clear_evaluation_contract=True` when custom interactive
        `Experimenter` orchestration is required). When updating `resource_units`, pass
        `[{"unit_id": ..., "description": ...}]` describing only objective hardware or concurrency
        topology (never transient node IDs or frontier scores).
        """
        self.require_tool_submission("complete_environment_study")
        if not self.workflow.runbook_path.is_file():
            raise ToolError(
                f"Write `{self.workflow.runbook_path}` on disk before calling `complete_environment_study`."
            )
        if evaluation_contract is not None and clear_evaluation_contract:
            raise ToolError(
                "Pass either `evaluation_contract={...}` or `clear_evaluation_contract=True`, not both."
            )
        if resource_units is not None:
            try:
                self.workflow.experiments.update_resource_units(
                    {entry.unit_id: entry.description for entry in resource_units}
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        sealed_files: int | None = None
        if clear_evaluation_contract:
            await self.workflow.experiments.deterministic.clear_contract(owner_id=self.agent_name)
        elif evaluation_contract is not None:
            try:
                manifest = await self.workflow.experiments.deterministic.register_contract(
                    evaluation_contract,
                    owner_id=self.agent_name,
                )
                sealed_files = len(manifest.entries) + len(manifest.workspace_entries)
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error
        self.completed_infra_ready = None if infra_ready is None else bool(infra_ready)
        self.workflow.experiments.runbook_ready = True
        self.workflow.experiments.deterministic.ensure_wave_supervisor()
        self.workflow.experiments.notify_queue()
        self.workflow.explorers.wake_all()
        self.workflow.save_checkpoint()
        payload: dict[str, object] = {
            "runbook_ready": True,
            "infra_ready": bool(self.completed_infra_ready),
            "units": list(self.workflow.experiments.resource_units),
            "deterministic_contract_active": (
                self.workflow.experiments.deterministic.contract is not None
            ),
            "summary": summary.strip(),
        }
        if sealed_files is not None:
            payload["readonly_sealed_files"] = sealed_files
        return payload

    async def register_evaluation_contract(
        self,
        evaluation_contract: DeterministicEvalContract | None = None,
        *,
        clear: bool = False,
        reason: str = "",
    ) -> dict[str, object]:
        """Register, update, or clear the session's 0-token `DeterministicEvalContract` and read-only seal.

        Contract commands receive all 17 `DETERMINISTIC_ENV_VAR_NAMES` (`FRSI_SESSION_DIR`,
        `FRSI_SHARED_DIR`, `FRSI_ITEM_DIR`, `FRSI_ARTIFACTS_DIR`, `FRSI_REPORT_JSON` as the
        output file path for `ExperimentReportSubmission` JSON, `FRSI_MILESTONES_FILE`,
        `FRSI_WORKSPACE`, `FRSI_PARENT_WORKSPACE`, `FRSI_RESIDENT_TOPOLOGY`,
        `FRSI_EXPECTED_EXECUTION_MODE`, `FRSI_TOPOLOGY_KEY`, `FRSI_EXPLORATION_ID`,
        `FRSI_EVALUATION_MODE`, `FRSI_EVALUATION_RUNG`, `FRSI_EVALUATION_SCOPE`,
        `FRSI_LEASED_UNITS`, and `FRSI_UNIT_COUNT`, plus matching `{workspace}` / `{units}` /
        `{report_json}` placeholders).
        """
        if (evaluation_contract is not None) == bool(clear):
            raise ToolError(
                "Pass either `evaluation_contract={...}` to arm/update 0-token deterministic "
                "evaluation or `clear=True` to fall back to `Experimenter` LLM orchestration."
            )
        if clear:
            await self.workflow.experiments.deterministic.clear_contract(owner_id=self.agent_name)
            return {
                "deterministic_contract_active": False,
                "reason": reason.strip(),
            }
        assert evaluation_contract is not None
        try:
            manifest = await self.workflow.experiments.deterministic.register_contract(
                evaluation_contract,
                owner_id=self.agent_name,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        return {
            "deterministic_contract_active": True,
            "readonly_sealed_files": len(manifest.entries) + len(manifest.workspace_entries),
            "exclusive_service": evaluation_contract.exclusive_service,
            "supports_hot_reload": evaluation_contract.supports_hot_reload,
            "supports_warm_reuse": evaluation_contract.supports_warm_reuse,
            "reason": reason.strip(),
        }

    async def set_experiment_capacity(
        self,
        resource_units: list[ResourceUnitSpec],
        reason: str = "",
    ) -> dict[str, object]:
        """Update live assignable `experiment_resources.units` with objective hardware topology descriptions."""
        try:
            self.workflow.experiments.update_resource_units(
                {entry.unit_id: entry.description for entry in resource_units}
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        if self.workflow.runbook_path.is_file():
            self.workflow.experiments.runbook_ready = True
        return {"units": list(self.workflow.experiments.resource_units), "reason": reason.strip()}

    async def claim_experiment(
        self,
        exploration_id: str | None = None,
        exploration_ids: list[str] | None = None,
        resource_ids: list[str] | None = None,
        execution_mode: ExecutionMode | None = None,
        reason: str = "",
    ) -> dict[str, object]:
        """Claim one or more queued nodes without ending the turn.

        Omit `resource_ids` or pass `[]` to share work fairly with idle peers.
        Explicit IDs select units for the batch, including units you already hold.
        Pass `execution_mode` (`'hot_reload'`, `'warm_reuse'`, or `'cold_start'`) when known so
        live duration estimates immediately calibrate startup-load vs active-eval components.
        """
        calls = self.active_step_calls
        if calls is None or calls.expected.step not in (
            ExperimenterStep.RUN_EXPERIMENT,
            ExperimenterStep.CHECK_EXPERIMENTS,
        ):
            raise ToolError(
                "`claim_experiment` is only available during active experiment measurement turns; "
                "finish this environment or maintenance turn first and claim queued runs on the "
                "next measurement turn."
            )
        targets: list[str] = []
        if exploration_id and exploration_id.strip():
            clean_single = exploration_id.strip().lstrip("#")
            if clean_single:
                targets.append(clean_single)
        for raw_id in exploration_ids or ():
            clean_id = str(raw_id).strip().lstrip("#")
            if clean_id and clean_id not in targets:
                targets.append(clean_id)
        if not targets:
            raise ToolError(
                "Pass `exploration_id` or non-empty `exploration_ids=[...]` to `claim_experiment`."
            )

        experiments = self.workflow.experiments
        if experiments.deterministic.fault_reason is not None:
            raise ToolError(
                "A deterministic evaluator fault is currently awaiting `STUDY_ENVIRONMENT` repair "
                f"({experiments.deterministic.fault_reason}); settle due leases first without "
                "claiming new queued runs until the shared harness or contract is repaired."
            )
        automatic = not resource_ids
        automatic_limit: int | None = None
        if automatic:
            allowance, ready_peers, _ = experiments.recommended_batch_claim_limit(
                owner=self.agent_name, target_ids=targets
            )
            if ready_peers:
                automatic_limit = allowance

        leases = []
        already_claimed_by_peer: list[str] = []
        deferred_for_idle_peers: list[str] = []
        hard_errors: list[str] = []
        newly_claimed_count = 0

        for target_eid in targets:
            existing_lease = experiments.active_leases.get(target_eid)
            if existing_lease is not None and existing_lease.owner == self.agent_name:
                if execution_mode is not None and existing_lease.execution_mode != execution_mode:
                    experiments.claim_units(
                        target_eid,
                        owner=self.agent_name,
                        resource_ids=resource_ids,
                        note=reason.strip(),
                        experimenter_model=self.agent_runtime.agent_config.model,
                        execution_mode=execution_mode,
                    )
                if automatic:
                    self.claimed_in_turn.add(existing_lease.item_id)
                    leases.append(existing_lease)
                    continue
            elif existing_lease is not None and existing_lease.owner:
                already_claimed_by_peer.append(target_eid)
                continue

            if automatic_limit is not None and newly_claimed_count >= automatic_limit:
                deferred_for_idle_peers.append(target_eid)
                continue

            try:
                lease = experiments.claim_units(
                    target_eid,
                    owner=self.agent_name,
                    resource_ids=resource_ids,
                    note=reason.strip(),
                    experimenter_model=self.agent_runtime.agent_config.model,
                    execution_mode=execution_mode,
                )
            except ValueError as error:
                err_msg = str(error)
                if "already leased by" in err_msg or "not `queued_for_experiment`" in err_msg:
                    already_claimed_by_peer.append(target_eid)
                    continue
                hard_errors.append(err_msg)
                break
            self.claimed_in_turn.add(lease.item_id)
            leases.append(lease)
            newly_claimed_count += 1

        if leases:
            self.workflow.save_checkpoint()
            payload: dict[str, object] = {
                "claimed": leases[0].item_id,
                "claimed_ids": [lease.item_id for lease in leases],
                "leased_units": list(leases[0].units),
                "leases": {lease.item_id: list(lease.units) for lease in leases},
                "estimated_seconds": {lease.item_id: lease.estimated_seconds for lease in leases},
            }
            if already_claimed_by_peer:
                payload["already_claimed_by_peer"] = already_claimed_by_peer
            if deferred_for_idle_peers:
                payload["deferred_for_idle_peers"] = deferred_for_idle_peers
            return payload

        owned_now = [
            eid
            for eid, active_lease in experiments.active_leases.items()
            if active_lease.owner == self.agent_name
        ]
        if deferred_for_idle_peers and owned_now:
            return {
                "claimed": None,
                "claimed_ids": [],
                "leases": {},
                "deferred_for_idle_peers": deferred_for_idle_peers,
                "active_owned_leases": owned_now,
            }
        if already_claimed_by_peer and not hard_errors:
            remaining_queued = [
                qid
                for qid in experiments.ordered_queued_ids(exclude_deferred=True)
                if qid not in already_claimed_by_peer
            ]
            if not remaining_queued and not owned_now:
                if (
                    not self.claimed_in_turn
                    and not self.tracked_in_turn
                    and not self.settled_in_turn
                ):
                    calls.outcome = "submitted"
                    self.agent_runtime.notify_step_completed()
                return {
                    "claimed": None,
                    "claimed_ids": [],
                    "leases": {},
                    "already_claimed_by_peer": already_claimed_by_peer,
                    "queue_drained_by_peer": True,
                }
            if owned_now and not remaining_queued:
                return {
                    "claimed": None,
                    "claimed_ids": [],
                    "leases": {},
                    "already_claimed_by_peer": already_claimed_by_peer,
                    "active_owned_leases": owned_now,
                }
            raise ToolError(
                f"Candidate(s) {already_claimed_by_peer} were just claimed by a peer Experimenter; "
                f"remaining queued candidate(s) available to claim now: {remaining_queued}."
            )
        raise ToolError(
            hard_errors[0] if hard_errors else "No eligible queued candidate could be claimed."
        )

    async def release_experiment_units(
        self,
        exploration_id: str,
    ) -> dict[str, object]:
        """Free `exploration_id`'s leased hardware units mid-turn when batching multiple runs before final report submission."""
        try:
            freed = self.workflow.experiments.finish_hardware_run_and_release_units(
                exploration_id,
                owner=self.agent_name,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        self.workflow.save_checkpoint()
        return {
            "exploration_id": exploration_id.strip(),
            "released_units": freed,
        }

    async def track_experiment(
        self,
        exploration_id: str,
        state: Literal["running", "waiting_for_capacity"] = "running",
        experiment_commands: list[str] | None = None,
        execution_mode: ExecutionMode | None = None,
        estimated_seconds: int | None = None,
        remaining_seconds: int | None = None,
        note: str = "",
        pid: int | None = None,
        cleanup_command: str = "",
        required_units: int | None = None,
        check_after_seconds: float | None = None,
    ) -> dict[str, object]:
        """Track a detached background run (with optional `execution_mode`, `remaining_seconds`, or remote `cleanup_command`) or defer awaiting capacity."""
        self.require_tool_submission("track_experiment", allow_multiple=True)
        eid = exploration_id.strip()
        if state == "waiting_for_capacity":
            if required_units is not None and required_units >= 1:
                self.workflow.exploration_pool.update(eid, required_units=int(required_units))
            if eid in self.workflow.experiments.active_leases:
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=f"Deferred waiting_for_capacity ({self.agent_name})",
                    requeue=True,
                    deferred=True,
                )
                if not cleaned_ok:
                    raise ToolError(
                        f"Could not free active lease on `#{eid}` ({cleanup_detail}); "
                        "verify process termination and call `release_interrupted_lease`."
                    )
            else:
                self.workflow.experiments.release_item_lease(eid, requeue=True, deferred=True)
            self.tracked_in_turn.add(eid)
            self.workflow.save_checkpoint()
            return {"exploration_id": eid, "state": "waiting_for_capacity"}

        item = self.workflow.exploration_pool.get(eid)
        if item.status not in ("queued_for_experiment", "experimenting"):
            raise ToolError(
                f"Item `#{eid}` is `{item.status}`, not active; verify host cleanup and call "
                "`release_interrupted_lease` to free its leased units."
            )

        lease = self.workflow.experiments.active_leases.get(eid)
        prospective_units = (
            list(lease.units)
            if lease is not None
            else self.workflow.experiments.free_units()[: max(1, item.required_units)]
        )
        effective_commands = (
            tuple(experiment_commands)
            if experiment_commands
            else (lease.experiment_commands if lease is not None else ())
        )
        effective_cleanup = cleanup_command.strip() or (
            lease.cleanup_command if lease is not None else ""
        )
        remote_units = find_units_requiring_cleanup_command(
            prospective_units,
            lease.unit_descriptions
            if lease is not None
            else self.workflow.experiments.resource_units,
            experiment_commands=effective_commands,
        )
        if remote_units and not effective_cleanup:
            raise ToolError(
                f"Remote or unidentified unit(s) {remote_units} require a non-empty "
                "`cleanup_command` in `track_experiment` (for example `colab-pool -a <acct> "
                "stop -s <job>` or `ssh <host> 'kill -TERM -<pgid>'`) so interrupted, "
                "invalidated, or paused runs tear down remote compute cleanly."
            )

        live_pool_updates: dict[str, object] = {}
        if item.status == "queued_for_experiment" and lease is not None:
            live_pool_updates.update(
                status="experimenting",
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        if lease is None:
            try:
                lease = self.workflow.experiments.claim_units(
                    eid,
                    owner=self.agent_name,
                    resource_ids=None,
                    note=note.strip(),
                    experimenter_model=self.agent_runtime.agent_config.model,
                    execution_mode=execution_mode,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        elif lease.co_lease_standby and not has_overlapping_active_runner(
            self.workflow.experiments,
            lease,
        ):
            settle_lease_standby_wait(self.workflow.experiments, lease)
        prev_exec_mode = lease.execution_mode
        lease.owner = self.agent_name
        lease.pid = pid
        lease.note = note.strip()
        if execution_mode is not None and lease.execution_mode != execution_mode:
            lease.execution_mode = execution_mode
            live_pool_updates["execution_mode"] = execution_mode
        if cleanup_command.strip():
            lease.cleanup_command = cleanup_command.strip()
        lease.interrupted = False
        lease.last_cleanup_status = ""
        if experiment_commands:
            cleaned_cmds = [cmd.strip() for cmd in experiment_commands if str(cmd).strip()]
            if cleaned_cmds:
                lease.experiment_commands = tuple(cleaned_cmds)
                live_pool_updates["experiment_commands"] = cleaned_cmds
        baseline_estimate, live_target = resolve_tracked_lease_duration_targets(
            self.workflow.exploration_pool.list(),
            lease=lease,
            explorer_expected_seconds=item.expected_duration_seconds,
            target_conditions=[tm.condition for tm in item.target_metrics],
            target_scopes=[tm.scope for tm in item.target_metrics],
            topology_key=lease.topology_key,
            required_units=item.required_units,
            execution_mode=execution_mode,
            previous_execution_mode=prev_exec_mode,
            explicit_estimated_seconds=estimated_seconds,
            remaining_seconds=remaining_seconds,
        )
        if lease.estimated_seconds != baseline_estimate:
            lease.estimated_seconds = baseline_estimate
            live_pool_updates["estimated_seconds"] = baseline_estimate
        lease.live_target_seconds = live_target
        if live_pool_updates:
            self.workflow.exploration_pool.update(eid, live_pool_updates)
        lease.check_after_seconds = max(1.0, float(check_after_seconds or 10.0))
        lease.due_at_monotonic = time.monotonic() + lease.check_after_seconds
        self.tracked_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        return {
            "exploration_id": eid,
            "state": "running",
            "leased_units": list(lease.units),
            "execution_mode": lease.execution_mode,
            "estimated_seconds": lease.estimated_seconds,
            "live_target_seconds": lease.live_target_seconds,
            "cleanup_command": lease.cleanup_command,
        }

    async def release_interrupted_lease(
        self,
        exploration_id: str,
        verification_note: str,
        *,
        disposition: InterruptedLeaseDisposition = "requeue",
        run_cleanup_command: bool = True,
    ) -> dict[str, object]:
        """Verify local/remote process termination and release an interrupted hardware lease directly."""
        self.require_tool_submission("release_interrupted_lease", allow_multiple=True)
        eid = exploration_id.strip()
        try:
            result = await verify_and_release_interrupted_lease(
                self.workflow.experiments,
                eid,
                experimenter_name=self.agent_name,
                verification_note=verification_note,
                disposition=disposition,
                run_cleanup_command=run_cleanup_command,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        return result

    async def return_queued_experiment(
        self,
        exploration_id: str,
        reason: str,
        *,
        disposition: Literal["bounce", "retire", "supersede", "defer"] = "bounce",
        retire: bool = False,
        resources_released: bool = True,
    ) -> dict[str, object]:
        """Bounce a pre-launch build fault back to `Explorer`, or retire/defer a redundant queued item."""
        self.require_tool_submission("return_queued_experiment", allow_multiple=True)
        if not resources_released:
            raise ToolError(
                "Terminate item processes and set `resources_released=True` before returning an experiment."
            )
        eid = exploration_id.strip()
        try:
            cur_item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError as error:
            raise ToolError(str(error)) from error
        if cur_item.status not in ("queued_for_experiment", "experimenting"):
            raise ToolError(
                f"Item `#{eid}` is `{cur_item.status}`, not awaiting measurement; verify host "
                "cleanup and call `release_interrupted_lease` to free any residual leased units."
            )
        if eid == BASELINE_ID and (retire or disposition in ("retire", "supersede")):
            raise ToolError("Baseline `#0` cannot be retired by `return_queued_experiment`.")
        should_retire = retire or disposition in ("retire", "supersede")
        cleaned_reason = reason.strip()
        if eid in self.workflow.experiments.active_leases:
            if disposition == "defer":
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=f"Deferred by {self.agent_name}: {cleaned_reason}",
                    requeue=True,
                    deferred=True,
                    owner_confirmed_released=resources_released,
                )
            else:
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=cleaned_reason,
                    retire_reason=cleaned_reason if should_retire else None,
                    bounce_reason=(
                        None if should_retire else f"Bounced before measurement: {cleaned_reason}"
                    ),
                    owner_confirmed_released=resources_released,
                )
            if not cleaned_ok:
                self.workflow.save_checkpoint()
                raise ToolError(
                    f"Could not free active lease on `#{eid}` ({cleanup_detail}); "
                    "verify process termination and call `release_interrupted_lease`."
                )
            self.settled_in_turn.add(eid)
            self.workflow.save_checkpoint()
            self.workflow.explorers.wake_all()
            return {"exploration_id": eid, "disposition": disposition}

        if disposition == "defer":
            self.workflow.experiments.release_item_lease(eid, requeue=True, deferred=True)
        else:
            try:
                self.workflow.experiments.return_queued_item(
                    eid,
                    reason=cleaned_reason,
                    retire=should_retire,
                )
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        return {"exploration_id": eid, "disposition": disposition}

    async def submit_experiment_report(self, exploration_id: str) -> dict[str, object]:
        """Validate `experiment_report.json` (plus optional `experiment_report.md`), persist metrics, and free units."""
        self.require_tool_submission("submit_experiment_report", allow_multiple=True)
        eid = exploration_id.strip()
        try:
            report = await self.workflow.experiments.publish_report_from_disk_async(
                eid,
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
                fallback_started_monotonic=self.run_turn_started_monotonic,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        return {
            "exploration_id": eid,
            "measurements_recorded": len(report.measurements),
        }

    async def record_baseline_reference_measurements(
        self,
        measurements: list[ExperimentMetricResult],
        summary: str = "",
        experiment_commands: list[str] | None = None,
    ) -> dict[str, object]:
        """Incrementally record or update `status='reference'` fast-screen baselines on `#0` without altering `#0.status` or `valid` metrics."""
        try:
            recorded_count, conditions = await asyncio.to_thread(
                self.workflow.experiments.record_baseline_reference_measurements,
                measurements,
                summary=summary,
                experiment_commands=experiment_commands or (),
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        self.workflow.explorers.wake_all()
        return {
            "exploration_id": BASELINE_ID,
            "reference_measurements_recorded": recorded_count,
            "conditions": conditions,
        }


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
