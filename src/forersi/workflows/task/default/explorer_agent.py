# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explorer role agent (`ExplorerAgent`) and step-gated research/implementation MCP tools.

Owns the per-seat MCP submission surface for `EXPLORER_STATE_GRAPH`:

    STUDY_PRIMARY --> complete_primary_study (target_profile.md + reference_landmarks.json)
    ADOPT_REFERENCE / PREPARE_BASELINE --> submit_reference_adoption | submit_exploration_item (#0)
    SELECT_DIRECTION --> submit_exploration_item (#k) | request_primary_study | report_no_viable_direction
    IMPLEMENT_AND_PROBE --> switch_primary_parent / submit_exploration_update (inline screen, queue, or retire)
    CONCLUDE_EXPLORATION --> submit_next_action (advance, direct full queue, fast-promote #0, BLIND_CHECK, or retire)
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.evaluation.metrics import compute_ancestors_map
from forersi.workflow_runtimes.evaluation.report import MetricTarget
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
    deduplicate_external_references,
    extract_portable_cache_ref,
    relativize_session_external_refs,
    transitive_non_baseline_ancestors,
)
from forersi.workflow_runtimes.exploration_pool.models import (
    NODE_PREFIX_PATH_RE,
    looks_like_local_file_path_description,
    normalize_knowledge_ref_entry,
)
from forersi.workflow_runtimes.exploration_pool.task import ReferenceBenchmark
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ReferenceLandmark,
    is_readonly_filesystem_path,
    read_authorized_public_ref_roots,
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentTurnError,
    is_conversation_local_turn_fault,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    find_unpublished_knowledge_staging_leaks,
    is_abstract_or_landing_stub_file,
    probe_network_reachability,
)
from forersi.workflow_runtimes.knowledge.store import (
    discover_effective_session_knowledge_roots,
    read_snapshot_package_provenance,
)
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.hotspots import write_codebase_hotspots
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint
from forersi.workflow_runtimes.workspaces.reclamation import (
    WorkspaceReplacement,
    promote_provisioned_workspace,
    provision_workspace_from_parent,
    resolve_parent_checkout_source,
)

from .checkpoint import (
    EvaluationMode,
    NextAction,
    TargetProfileStudyMode,
    is_canonical_evaluation_mode,
)
from .frontier_cas import find_conflicting_frontier_peers, normalize_mechanism_family_key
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
    "ExplorerAgent",
]

_DOMAIN_TOOL_ERRORS = (ValidationError, ValueError, OSError, RuntimeError)
_SINGLE_ANCHOR_BRANCH_GUIDANCE = (
    "Branch from a single verified anchor (the current score leader, a specialist or leaner "
    "earlier `mature` node, an unabsorbed `mature` branch, or `#0`) and submit a "
    "fresh-mechanism exploration in this same turn instead."
)


class ParentExplorationNote(BaseModel):
    """Structured per-parent attribution note avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    parent_id: SingleLineText = Field(description="Parent exploration ID (e.g. `'0'` or `'#2'`).")
    note: RequiredText = Field(
        description="Concrete contribution or delta relative to `parent_id`."
    )


class DiscoveredReferenceLandmark(ReferenceBenchmark):
    """Calibrated external reference anchor persisted to `<session>/shared/reference_landmarks.json`."""

    model_config = ConfigDict(extra="forbid")
    condition: str = Field(
        default="default",
        description="Evaluation condition matching `#0` (`ExperimentMetricResult.condition`).",
    )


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
        self._turn_frontier_seen_ids: set[str] | None = None
        self._turn_frontier_cas_bounced: bool = False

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
    # Inbox wakeup and step-gated MCP tool mutations
    # ------------------------------------------------------------------

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
        """Wake `ExplorerPoolDriver` when a direct peer or oversight notice arrives."""
        _ = sender
        self.workflow.explorers.wake_all(reconsider_parked=False)

    async def request_submission(self, *args: Any, **kwargs: Any) -> bool:
        """Snapshot frontier generation at turn entry for optimistic concurrency collision checks."""
        self._snapshot_turn_frontier()
        try:
            return await super().request_submission(*args, **kwargs)
        finally:
            self._turn_frontier_seen_ids = None
            self._turn_frontier_cas_bounced = False

    def _snapshot_turn_frontier(self) -> None:
        """Capture current exploration pool IDs right as this Explorer turn starts."""
        self._turn_frontier_seen_ids = {
            eid
            for existing in self.workflow.exploration_pool.list()
            if (eid := (existing.exploration_id or "").strip())
        }
        self._turn_frontier_cas_bounced = False

    def _check_frontier_cas_collision(
        self,
        pool_items_now: Sequence[ExplorationItem],
        *,
        parent_exploration_ids: Sequence[str] = (),
        target_metrics: Sequence[MetricTarget] = (),
        mechanism_family: str = "",
        exclude_exploration_id: str | None = None,
    ) -> None:
        """Bounce once when a newly registered peer conflicts in target scope and mechanism family or parent branch."""
        if self._turn_frontier_seen_ids is None or self._turn_frontier_cas_bounced:
            return
        new_peers = find_conflicting_frontier_peers(
            pool_items_now,
            seen_ids=self._turn_frontier_seen_ids,
            self_explorer_name=self.agent_name,
            candidate_parents=parent_exploration_ids,
            candidate_target_metrics=target_metrics,
            candidate_mechanism_family=mechanism_family,
            exclude_exploration_id=exclude_exploration_id,
        )
        if not new_peers:
            return
        self._turn_frontier_seen_ids = {
            eid for it in pool_items_now if (eid := (it.exploration_id or "").strip())
        }
        self._turn_frontier_cas_bounced = True
        peer_lines: list[str] = []
        for peer in new_peers[-6:]:
            parents_txt = (
                ", ".join(f"#{p}" for p in peer.parent_exploration_ids)
                if peer.parent_exploration_ids
                else "#0"
            )
            fam_txt = f" [family: {peer.mechanism_family}]" if peer.mechanism_family else ""
            peer_lines.append(
                f"- `#{peer.exploration_id}` ({peer.status}, by `{peer.explorer_name or 'peer'}`, "
                f"parents: {parents_txt}){fam_txt}: {peer.name}"
            )
        extra_note = f"\n- ... and {len(new_peers) - 6} more" if len(new_peers) > 6 else ""
        raise ToolError(
            f"Frontier changed in your scope after your turn snapshot: {len(new_peers)} "
            "overlapping peer node(s) registered while you were scoping:\n"
            + "\n".join(peer_lines)
            + extra_note
            + "\nReview these overlapping peers before committing: if your direction duplicates "
            "them, pivot to an orthogonal mechanism, sub-benchmark, or parent branch; if it is "
            "genuinely distinct, re-submit in this same turn (your frontier snapshot has been "
            "refreshed)."
        )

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
        if not continue_study and self.workflow.target_profile_path.is_file():
            profile_text = ""
            with suppress(OSError, UnicodeDecodeError):
                profile_text = self.workflow.target_profile_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
            if leaked_staging := find_unpublished_knowledge_staging_leaks(profile_text):
                raise ToolError(
                    f"`{self.workflow.target_profile_path}` references private unpublished "
                    f"knowledge staging marker(s) ({', '.join(f'`{t}`' for t in leaked_staging)}). "
                    "Remove all staging paths (`staging_knowledge/`, `staging_overlay/`, "
                    "`staging_state.json`, `[待盲审暂存]`) from `target_profile.md` and cite only "
                    "blind-verified published cards under `<session>/knowledge/` or active "
                    "mounted `runtime/knowledge/*` packages."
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
            landmarks_count = _persist_discovered_reference_landmarks(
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
        except _DOMAIN_TOOL_ERRORS as error:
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
        search_roots, node_roots = self._collect_description_path_roots(
            description=description,
            parent_exploration_ids=parent_exploration_ids,
            code_workspace_path=code_workspace_path,
            is_baseline=is_baseline,
        )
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
                session_directory=self.workflow.session_directory,
                literature_dir=self.workflow.shared_cache.literature_dir,
                repos_dir=self.workflow.shared_cache.repos_dir,
                authorized_public_roots=(
                    ()
                    if is_baseline
                    else read_authorized_public_ref_roots(
                        self.workflow.session_directory,
                        launch_cwd=self.agent_runtime.effective_working_directory(),
                    )
                ),
            )
            clean_kb_refs = _validate_knowledge_refs_exist(
                knowledge_refs,
                session_directory=self.workflow.session_directory,
                knowledge_directory=self.workflow.knowledge_store.directory,
            )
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
        except _DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error

        validated_supersede_ids: tuple[str, ...] = ()
        if not is_baseline:
            validated_supersede_ids = self._resolve_synthesis_and_supersede_ids(
                candidate_parents=parents,
                raw_supersede_ids=supersede_queued_ids,
            )

        rev = self.workflow.task.current_task
        rev_num = rev.revision_number if rev is not None else 1

        if is_baseline:
            ws_cand = safe_expanduser(code_workspace_path) if code_workspace_path else None
            if ws_cand is None or not ws_cand.is_dir():
                raise ToolError(
                    f"Create `#0` workspace under `{self.workflow.workspaces_directory}/0-<name>` "
                    "and pass its path in `code_workspace_path`."
                )
            ws_path = ws_cand.resolve()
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
            except _DOMAIN_TOOL_ERRORS as error:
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
        # Atomic scoped CAS check immediately before `exploration_pool.add` (no `await` in between).
        self._check_frontier_cas_collision(
            self.workflow.exploration_pool.list(),
            parent_exploration_ids=parents,
            target_metrics=sub.target_metrics,
            mechanism_family=sub.mechanism_family,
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
        ws_cand = safe_expanduser(code_workspace_path) if code_workspace_path else None
        explicit_ws = (
            ws_cand.resolve() if ws_cand is not None and ws_cand.is_dir() else None
        )
        scratch_ws = (
            Path(slot.scratch_workspace_path).resolve() if slot.scratch_workspace_path else None
        )
        default_target_ws = (
            self.workflow.workspaces_directory / f"{eid}-{_slugify_workspace_label(sub.name)}"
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
        except _DOMAIN_TOOL_ERRORS as error:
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
                    session_directory=self.workflow.session_directory,
                    literature_dir=self.workflow.shared_cache.literature_dir,
                    repos_dir=self.workflow.shared_cache.repos_dir,
                    authorized_public_roots=(
                        ()
                        if eid == BASELINE_ID
                        else read_authorized_public_ref_roots(
                            self.workflow.session_directory,
                            launch_cwd=self.agent_runtime.effective_working_directory(),
                        )
                    ),
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        if knowledge_refs is not None:
            try:
                updates["knowledge_refs"] = _validate_knowledge_refs_exist(
                    knowledge_refs,
                    session_directory=self.workflow.session_directory,
                    knowledge_directory=self.workflow.knowledge_store.directory,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        if reusable_contributions is not None:
            updates["reusable_contributions"] = _normalize_text_entries(reusable_contributions)

        validated_supersede_ids: tuple[str, ...] = ()
        retiring_via_disproof = bool(not has_experiment and disproof_summary and eid != BASELINE_ID)
        if retiring_via_disproof and supersede_queued_ids:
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

        if eid != BASELINE_ID and not retiring_via_disproof:
            validated_supersede_ids = self._resolve_synthesis_and_supersede_ids(
                candidate_parents=effective_parents,
                raw_supersede_ids=supersede_queued_ids,
                exclude_exploration_id=eid,
                strip_baseline_and_self_supersedes=True,
                enforce_cadence=(parent_exploration_ids is not None),
                prior_parents=item.parent_exploration_ids,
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

        if retiring_via_disproof:
            assert disproof_summary is not None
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

        if eid != BASELINE_ID:
            prior_family_low = normalize_mechanism_family_key(item.mechanism_family or "")
            next_family_low = (
                normalize_mechanism_family_key(str(updates["mechanism_family"]))
                if "mechanism_family" in updates
                else ""
            )
            added_new_parent = bool(
                parent_exploration_ids is not None
                and set(_clean_exploration_ids(effective_parents))
                - set(_clean_exploration_ids(item.parent_exploration_ids))
            )
            is_cross_direction_change = added_new_parent or bool(
                prior_family_low and next_family_low and next_family_low != prior_family_low
            )
            if is_cross_direction_change:
                # Enforce scoped Frontier CAS before any irreversible pool/disk mutation or retirement.
                self._check_frontier_cas_collision(
                    self.workflow.exploration_pool.list(),
                    parent_exploration_ids=effective_parents,
                    target_metrics=item_for_validation.target_metrics,
                    mechanism_family=item_for_validation.mechanism_family,
                    exclude_exploration_id=eid,
                )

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
                except _DOMAIN_TOOL_ERRORS as error:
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
            except _DOMAIN_TOOL_ERRORS as error:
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
        clean_kb_refs: list[str] | None = None
        if knowledge_refs is not None:
            try:
                clean_kb_refs = _validate_knowledge_refs_exist(
                    knowledge_refs,
                    session_directory=self.workflow.session_directory,
                    knowledge_directory=self.workflow.knowledge_store.directory,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        clean_reusable = (
            tuple(_normalize_text_entries(reusable_contributions))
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
            except _DOMAIN_TOOL_ERRORS as error:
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

    # ------------------------------------------------------------------
    # Private synthesis, supersede, path-root, and capacity helpers
    # ------------------------------------------------------------------

    def _collect_description_path_roots(
        self,
        *,
        description: str,
        parent_exploration_ids: Sequence[str] | None,
        code_workspace_path: str | None,
        is_baseline: bool,
    ) -> tuple[list[Path], dict[str, list[Path]]]:
        """Gather session, parent-checkout, and node-directory roots to detect bare path descriptions."""
        search_roots: list[Path] = [
            self.workflow.session_directory,
            self.workflow.shared_directory,
            self.workflow.workspaces_directory,
            self.agent_runtime.effective_working_directory(),
        ]
        if (
            code_workspace_path
            and code_workspace_path.strip()
            and (ws_root := safe_expanduser(code_workspace_path.strip())) is not None
        ):
            search_roots.append(ws_root)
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
                    ws_p = safe_expanduser(parent_item.code_workspace_path)
                    if ws_p is not None:
                        roots_for_node.append(ws_p)
                        if not is_baseline:
                            search_roots.append(ws_p)
                item_dir = self.workflow.exploration_pool.item_directory(
                    clean_pid,
                    parent_item.name,
                )
                roots_for_node.append(item_dir)
        return search_roots, node_roots

    def _resolve_synthesis_and_supersede_ids(
        self,
        *,
        candidate_parents: Sequence[str],
        raw_supersede_ids: Sequence[str] | None,
        exclude_exploration_id: str | None = None,
        strip_baseline_and_self_supersedes: bool = False,
        enforce_cadence: bool = True,
        prior_parents: Sequence[str] | None = None,
    ) -> tuple[str, ...]:
        """Validate explicit supersedes, auto-cover queued subset merges, and enforce synthesis cadence."""
        pool_items_now = self.workflow.exploration_pool.list()
        items_by_id = {
            item_id: existing_item
            for existing_item in pool_items_now
            if (item_id := (existing_item.exploration_id or "").strip())
        }
        ancestors_by_id = compute_ancestors_map(pool_items_now)
        explicit_supersedes: Sequence[str] | None = raw_supersede_ids
        if strip_baseline_and_self_supersedes:
            exclude_set = (
                (BASELINE_ID, exclude_exploration_id) if exclude_exploration_id else (BASELINE_ID,)
            )
            explicit_supersedes = _clean_exploration_ids(
                raw_supersede_ids,
                exclude_ids=exclude_set,
            )

        validated_supersede_ids: tuple[str, ...] = ()
        if explicit_supersedes:
            validated_supersede_ids = self._validate_direction_supersede_ids(
                explicit_supersedes,
                candidate_parents=candidate_parents,
                items_by_id=items_by_id,
                ancestors_by_id=ancestors_by_id,
            )
        if is_multi_parent_synthesis(candidate_parents, items_by_id):
            auto_superseded = tuple(
                sid
                for sid in self._find_covered_queued_subset_merges(
                    candidate_parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    ancestors_by_id=ancestors_by_id,
                    already_superseded=validated_supersede_ids,
                )
                if sid != exclude_exploration_id
            )
            if auto_superseded:
                validated_supersede_ids = tuple(
                    dict.fromkeys((*validated_supersede_ids, *auto_superseded))
                )
            if enforce_cadence:
                check_cadence_limits = (
                    True
                    if prior_parents is None
                    else not is_multi_parent_synthesis(prior_parents, items_by_id)
                )
                self._enforce_synthesis_cadence_guard(
                    candidate_parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    ancestors_by_id=ancestors_by_id,
                    superseded_queued_ids=validated_supersede_ids,
                    exclude_exploration_id=exclude_exploration_id,
                    check_cadence_limits=check_cadence_limits,
                )
        return validated_supersede_ids

    def _validate_direction_supersede_ids(
        self,
        raw_supersede_ids: Sequence[str] | None,
        *,
        candidate_parents: Sequence[str],
        items_by_id: Mapping[str, ExplorationItem],
        ancestors_by_id: Mapping[str, frozenset[str]] | None = None,
    ) -> tuple[str, ...]:
        """Validate unstarted `queued_for_experiment` drafts retired on `submit_exploration_item`."""
        cleaned_ids = _clean_exploration_ids(raw_supersede_ids)
        if not cleaned_ids:
            return ()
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
            sup_parents = set(_clean_exploration_ids(sup_item.parent_exploration_ids))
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
            existing_parents = _clean_exploration_ids(existing.parent_exploration_ids)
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
        clean_parents = _clean_exploration_ids(parents)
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
            existing_parents = _clean_exploration_ids(existing.parent_exploration_ids)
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
                f"Search-tree synthesis spacing requires at least {min_spacing} hardware-evaluated "
                f"or active non-merge exploration node(s) (excluding zero-hardware local retirements) "
                f"between consecutive multi-parent merges, but only "
                f"{cadence.non_merge_nodes_since_last_merge} qualifying non-merge node(s) have "
                f"opened since merge `#{cadence.last_merge_id}`{active_clause}. "
                f"{_SINGLE_ANCHOR_BRANCH_GUIDANCE}"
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
            self.workflow.request_workspace_reclamation()


# ------------------------------------------------------------------
# Module-private normalization, landmark persistence, and slug helpers
# ------------------------------------------------------------------


def _normalize_text_entries(values: Sequence[str] | None) -> list[str]:
    """Collapse internal whitespace and omit blank entries from a string sequence."""
    return [" ".join(entry.split()) for entry in (values or ()) if str(entry).strip()]


def _clean_exploration_ids(
    raw_ids: Sequence[str] | None,
    *,
    exclude_ids: Collection[str] = (),
) -> tuple[str, ...]:
    """Normalize `#`-prefixed exploration IDs in insertion order while dropping `exclude_ids`."""
    excluded = {entry.strip().lstrip("#") for entry in exclude_ids if entry and entry.strip()}
    return tuple(
        dict.fromkeys(
            clean_id
            for raw_id in (raw_ids or ())
            if isinstance(raw_id, str)
            and (clean_id := raw_id.strip().lstrip("#"))
            and clean_id not in excluded
        )
    )


def _resolve_cached_external_ref_path(
    ref: str,
    *,
    literature_dir: Path | None,
    repos_dir: Path | None,
) -> tuple[str | None, Path | None]:
    """Return `('literature' | 'repos' | None, resolved_path)` via `extract_portable_cache_ref`."""
    pair = extract_portable_cache_ref(
        ref,
        literature_dir=literature_dir,
        repos_dir=repos_dir,
    )
    if pair is None:
        return None, None
    kind, rel = pair
    base_dir = literature_dir if kind == "literature" else repos_dir
    return (kind, base_dir / rel) if base_dir is not None else (kind, Path(f"cache/{kind}/{rel}"))


def _normalize_and_validate_external_refs(
    external_refs: Sequence[str] | None,
    *,
    is_baseline: bool,
    session_directory: Path | None = None,
    literature_dir: Path | None = None,
    repos_dir: Path | None = None,
    authorized_public_roots: Sequence[Path] = (),
) -> list[str]:
    """Normalize to portable `cache/` paths, verify on-disk assets, and deduplicate `external_refs`."""
    cleaned = _normalize_text_entries(external_refs)
    if not is_baseline and cleaned:
        normalized: list[str] = []
        invalid: list[str] = []
        for raw_ref in cleaned:
            canonical = normalize_external_reference(
                raw_ref,
                literature_dir=literature_dir,
                repos_dir=repos_dir,
                authorized_roots=authorized_public_roots,
            )
            if canonical is None:
                invalid.append(raw_ref)
            elif canonical not in normalized:
                normalized.append(canonical)
        if invalid:
            auth_clause = (
                ", or authorized `constraints.readonly_public_refs` paths declared by the task"
                if authorized_public_roots
                else ""
            )
            raise ValueError(
                f"`external_refs` entries {invalid} are not valid external primary references "
                "(local workspace/session/container paths and bare `cache/` relative paths are "
                "rejected). Pass external URLs (`https://...`), paper IDs (`arxiv:...`, "
                "`doi:...`, `openreview:...`), external repositories (`<org>/<repo>`, "
                "`github.com/...`), specific `SharedCache` assets under `cache/repos/<name>` "
                f"and `cache/literature/<file>`{auth_clause} (brief trailing parenthetical notes "
                "are stripped automatically; pass `knowledge/<category>/<slug>.md` in "
                "`knowledge_refs=[...]` instead, or leave `external_refs=[]` when no external "
                "source applies)."
            )
        missing_cache: list[str] = []
        empty_cache: list[str] = []
        writable_auth: list[str] = []
        abstract_stubs: list[str] = []
        for ref in normalized:
            cache_kind, resolved_path = _resolve_cached_external_ref_path(
                ref,
                literature_dir=literature_dir,
                repos_dir=repos_dir,
            )
            is_authorized_public_path = False
            if cache_kind is None:
                if (
                    authorized_public_roots
                    and (auth_path := safe_expanduser(ref)) is not None
                    and auth_path.is_absolute()
                ):
                    resolved_path = auth_path
                    is_authorized_public_path = True
                else:
                    continue
            if resolved_path is None or not resolved_path.exists():
                missing_cache.append(ref)
                continue
            if is_authorized_public_path and not is_readonly_filesystem_path(resolved_path):
                writable_auth.append(ref)
                continue
            if resolved_path.is_file():
                with suppress(OSError):
                    if resolved_path.stat().st_size == 0:
                        empty_cache.append(ref)
                        continue
            if cache_kind == "literature" and is_abstract_or_landing_stub_file(resolved_path):
                abstract_stubs.append(ref)
        if missing_cache:
            raise ValueError(
                f"`external_refs` entries {missing_cache} point to non-existent `SharedCache` "
                "or authorized reference paths on disk. Download or clone the source atomically "
                "into `SharedCache` and read it first, or pass a real existing path / canonical "
                "external paper or repo ID."
            )
        if writable_auth:
            raise ValueError(
                f"`external_refs` entries {writable_auth} are writable on disk and cannot be "
                "cited as read-only public references. Cite only genuinely read-only files under "
                "`constraints.readonly_public_refs`, `SharedCache` assets, or external URLs/IDs."
            )
        if empty_cache:
            raise ValueError(
                f"`external_refs` entries {empty_cache} point to 0-byte empty files on disk. "
                "Re-download the full source atomically (`mktemp` + `mv`) and verify its contents "
                "before citing it."
            )
        if abstract_stubs:
            raise ValueError(
                f"`external_refs` entries {abstract_stubs} point to abstract/landing HTML stub "
                "pages in `cache/literature/` rather than genuine full-text documents. Fetch the "
                "full-text PDF (`arxiv.org/pdf/...`), full HTML paper (`arxiv.org/html/...`), "
                "LaTeX source, official tutorial, or shallow-cloned repository into "
                "`cache/literature/` or `cache/repos/` and inspect its derivations or code before citing it."
            )
        return deduplicate_external_references(
            normalized,
            literature_dir=literature_dir,
            repos_dir=repos_dir,
            authorized_roots=authorized_public_roots,
        )
    if is_baseline and cleaned:
        return relativize_session_external_refs(
            cleaned,
            session_dir=session_directory,
            literature_dir=literature_dir,
            repos_dir=repos_dir,
        )
    return cleaned


_INDEX_DISPROVED_PREFIX_RE = re.compile(
    r"^(?:disproved|falsified|narrowed|invalidated|overridden|superseded)\s*:\s*",
    re.IGNORECASE,
)


def _is_knowledge_index_ref(raw_ref: str) -> bool:
    """Return `True` when `raw_ref` points to a knowledge `index.md` directory listing."""
    text = raw_ref.strip().strip("`'\"")
    if not text:
        return False
    text = _INDEX_DISPROVED_PREFIX_RE.sub("", text).strip().strip("`'\"")
    text = text.split(" (", 1)[0].strip().strip("`'\"")
    normalized = text.replace("\\", "/").strip().rstrip(".,;:!?)]}'\"`").rstrip("/")
    if not normalized or "://" in normalized:
        return False
    return normalized.rsplit("/", 1)[-1].lower() == "index.md"


def _validate_knowledge_refs_exist(
    knowledge_refs: Sequence[str] | None,
    *,
    session_directory: Path,
    knowledge_directory: Path,
) -> list[str]:
    """Verify every cited `knowledge_refs` path resolves to a real on-disk session or mounted knowledge file."""
    cleaned = _normalize_text_entries(knowledge_refs)
    if not cleaned:
        return []
    session_root = session_directory.expanduser().resolve()
    kb_root_dir = knowledge_directory.expanduser().resolve()
    mounted_roots = discover_effective_session_knowledge_roots(session_root)
    mounted_pkg_tokens: set[str] = set()
    for mounted in mounted_roots:
        mounted_pkg_tokens.add(mounted.name.lower())
        manifest_name, _, _ = read_snapshot_package_provenance(mounted)
        if manifest_name:
            mounted_pkg_tokens.add(manifest_name.lower())
    staging_refs: list[str] = []
    index_refs: list[str] = []
    superseded_refs: list[tuple[str, str]] = []
    missing: list[str] = []
    for raw_ref in cleaned:
        if find_unpublished_knowledge_staging_leaks(raw_ref):
            staging_refs.append(raw_ref)
            continue
        if _is_knowledge_index_ref(raw_ref):
            index_refs.append(raw_ref)
            continue
        norm_path, _ = normalize_knowledge_ref_entry(raw_ref, allow_bare_category=True)
        if not norm_path or ".." in Path(norm_path).parts:
            missing.append(raw_ref)
            continue
        candidates: list[Path] = [session_root / norm_path]
        if norm_path.startswith("knowledge/"):
            tail = norm_path.removeprefix("knowledge/")
            candidates.append(kb_root_dir / tail)
            for mounted in mounted_roots:
                candidates.append(mounted / tail)
                candidates.append(mounted.parent / tail)
        elif norm_path.startswith("local/knowledge/"):
            tail = norm_path.removeprefix("local/knowledge/")
            for mounted in mounted_roots:
                candidates.append(mounted / tail)
                candidates.append(mounted.parent / tail)
        raw_path_text = raw_ref.split(" (", 1)[0].strip().strip("`'\"")
        raw_p = safe_expanduser(raw_path_text)
        if raw_p is not None and raw_p.is_absolute():
            candidates.append(raw_p)
        if any(cand.exists() for cand in candidates):
            continue
        # If a seat cited a pruned mounted card (`runtime/knowledge/<pkg>/<cat>/<slug>.md`,
        # `knowledge/<pkg>/<cat>/<slug>.md`, `local/knowledge/<pkg>/<cat>/<slug>.md`, or its
        # companion directory), redirect cleanly to the authoritative session override card.
        override_target: str | None = None
        for prefix in ("runtime/knowledge/", "local/knowledge/", "knowledge/"):
            if not norm_path.startswith(prefix):
                continue
            parts = norm_path.removeprefix(prefix).split("/")
            if len(parts) < 3:
                break
            if prefix != "runtime/knowledge/" and parts[0].lower() not in mounted_pkg_tokens:
                break
            logical_rel = "/".join(parts[1:])
            card_rel = (
                logical_rel
                if len(parts) == 3 and parts[2].endswith(".md")
                else f"{parts[1]}/{parts[2]}.md"
            )
            if (kb_root_dir / logical_rel).exists():
                override_target = f"knowledge/{logical_rel}"
            elif (kb_root_dir / card_rel).exists():
                override_target = f"knowledge/{card_rel}"
            break
        if override_target is not None:
            superseded_refs.append((raw_ref, override_target))
        else:
            missing.append(raw_ref)
    if staging_refs:
        raise ValueError(
            f"`knowledge_refs` entries {staging_refs} point to unpublished private knowledge "
            "staging (`staging_knowledge/`). Never cite unpublished staging drafts; cite only "
            "blind-verified published cards under `<session>/knowledge/` or active mounted "
            "`runtime/knowledge/*` packages (or pass `knowledge_refs=[]`)."
        )
    if index_refs:
        raise ValueError(
            f"`knowledge_refs` entries {index_refs} point to `index.md`, which is only a "
            "directory listing. Cite only `<category>/<slug>.md` cards whose full body you "
            "actually opened and verified on disk (or pass `knowledge_refs=[]`)."
        )
    if superseded_refs:
        redirects = "; ".join(f"`{old}` -> `{new}`" for old, new in superseded_refs)
        raise ValueError(
            f"`knowledge_refs` cites mounted knowledge card(s) already superseded and pruned by "
            f"published session override card(s): {redirects}. Open and cite the authoritative "
            "`knowledge/<category>/<slug>.md` card(s) instead."
        )
    if missing:
        raise ValueError(
            f"`knowledge_refs` entries {missing} do not exist under `<session>/knowledge/` or "
            "mounted `runtime/knowledge/*` roots. Cite only verified existing knowledge card or "
            "companion probe paths (or pass `knowledge_refs=[]` when none apply)."
        )
    return cleaned


def _persist_discovered_reference_landmarks(
    session_directory: Path,
    landmarks: Sequence[DiscoveredReferenceLandmark | ReferenceLandmark] | None,
    superseded_labels: Sequence[str] | None = None,
    *,
    no_external_benchmarks: bool | None = None,
) -> int:
    """Atomically merge `STUDY_PRIMARY` landmarks via `write_discovered_landmarks` and return total count."""
    normalized: list[ReferenceLandmark | dict[str, object]] = [
        item if isinstance(item, ReferenceLandmark) else item.model_dump(mode="json")
        for item in (landmarks or ())
    ]
    write_discovered_landmarks(
        session_directory,
        normalized,
        tuple(superseded_labels or ()),
        no_external_benchmarks=no_external_benchmarks,
    )
    return len(read_reference_landmarks(session_directory))


def _slugify_workspace_label(name: str) -> str:
    """Convert an exploration `name` into a clean filesystem directory suffix."""
    chars = [ch if ch.isalnum() else "-" for ch in name.strip()]
    collapsed = "-".join(part for part in "".join(chars).split("-") if part)
    return (collapsed[:48] or "node").strip("-")
