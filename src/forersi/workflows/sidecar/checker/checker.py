# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Fresh-context blind `CheckerAgent`, Zero-Prose verification prompts, and verdict schemas."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import format_human_list, merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.knowledge_base import KnowledgeKind, validate_knowledge_markdown
from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    operator_intent_file_path,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.telemetry_header import build_checker_telemetry_header
from forersi.workflow_runtimes.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_change_ledger import (
    collect_candidate_diff_coordinates,
    summarize_artifacts_inventory,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    provision_workspace_checkout_readonly,
    remove_provisioned_workspace,
)
from forersi.workflows.principles import resolve_principle_paths

if TYPE_CHECKING:
    from .workflow import SidecarCheckerWorkflow

type RejectionKind = Literal["none", "prose_only", "premise_or_bloat"]
type ConclusionValidator = Callable[[ExplorationItem, Sequence[str], bool, str], None]

__all__ = [
    "UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS",
    "CheckerAgent",
    "ConclusionValidator",
    "CoordinatorAgent",
    "KnowledgeNoteProposal",
    "PublicationCandidateSpec",
    "PublicationCheck",
    "PublicationVerdict",
    "ReferenceCheckDecision",
    "RejectionKind",
    "TaskStopConfirmation",
    "collect_shared_reference_frame_paths",
    "provision_verification_workspace",
]

UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS = 1800.0

SHARED_REFERENCE_FRAME_SPECS: tuple[tuple[str, str], ...] = (
    ("Target bottleneck & capability-probe profile", "target_profile.md"),
    ("Primary external research & floor corpus", "research_corpus.md"),
    ("Calibrated external reference landmarks", "reference_landmarks.json"),
    ("Verified execution environment & canonical evaluation runbook", "experiment_runbook.md"),
)


class KnowledgeNoteProposal(BaseModel):
    """Optional first-hand knowledge article proposed by an Explorer on a breakthrough settlement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: KnowledgeKind = "knowledge"
    relative_path: SingleLineText = Field(
        description="Relative Markdown path under `<kind>/` (for example `kernels/tiling-ceiling.md`)."
    )
    title: SingleLineText = Field(description="Concise technical article title.")
    summary: SingleLineText = Field(
        description="1-line index summary stating target sub-problem, applicability premises, and reuse payoff."
    )
    body_markdown: RequiredText = Field(
        description="5-section bold-free knowledge article Markdown (`# Title`, Motivation, Principles and Analysis, Method, Results and Boundaries, References)."
    )

    def validated_markdown(self) -> str:
        """Validate 5-section article structure before blind review or atomic KB commit."""
        validate_knowledge_markdown(self.body_markdown, kind=self.kind)
        return self.body_markdown


@dataclass(frozen=True, slots=True)
class PublicationCandidateSpec:
    """Immutable inputs describing one candidate node submitted for blind `Checker` sign-off."""

    exploration_id: str
    is_baseline: bool
    publish: bool
    is_finish: bool
    requested_adopted_conditions: tuple[str, ...]
    author_claim_headline: str
    verification_workspace: Path | None = None
    knowledge_note: KnowledgeNoteProposal | None = None
    working_mode_reflection: str = ""


class PublicationVerdict(BaseModel):
    """Blind verification verdict for one candidate node in `submit_publication_check`."""

    model_config = ConfigDict(extra="forbid")

    exploration_item_id: RequiredText
    approved: bool
    rejection_kind: RejectionKind = Field(
        default="none",
        description=(
            "Use `'none'` when `approved=True`; `'prose_only'` ONLY when code and measurements are "
            "100% valid/clean and solely the conclusion text overstated scope; `'premise_or_bloat'` "
            "when direction, premise, workload parity, metric gain, or code cleanliness failed."
        ),
    )
    made_progress: bool = False
    adopted_conditions: list[SingleLineText] = Field(default_factory=list)
    invalidate_measurements: bool = False
    approve_knowledge_note: bool = Field(
        default=True,
        description="Whether to commit the candidate's attached `KnowledgeNoteProposal` (if any) into `<session>/knowledge_base/`.",
    )
    falsified_landmark_labels: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Optional external reference landmark labels in `shared/reference_landmarks.json` whose "
            "physical disproof or protocol incompatibility under `#0` was verified firsthand by Checker "
            "on this candidate's raw code and `artifacts/`."
        ),
    )
    independent_reconstruction: RequiredText = Field(
        description=(
            "Concise summary of the applied review principles, full post-edit modules and callers "
            "verified on disk, and raw `artifacts/` behavior compared against `#0`, external floors, "
            "and target ceilings."
        )
    )
    adversarial_probe_attempted: RequiredText = Field(
        description="Concrete boundary, parity, or adversarial check executed or verified against raw files."
    )
    inspected_primary_paths: list[RequiredText] = Field(min_length=1)
    followup_notes: list[RequiredText] = Field(default_factory=list)
    reason: RequiredText


class TaskStopConfirmation(BaseModel):
    """Independent blind confirmation that a whole-task `stop_conditions` criterion is met."""

    model_config = ConfigDict(extra="forbid")

    stop_condition: RequiredText
    reason: RequiredText


class PublicationCheck(BaseModel):
    """Batch blind verification payload submitted via `submit_publication_check`."""

    model_config = ConfigDict(extra="forbid")

    verdicts: list[PublicationVerdict] = Field(min_length=1)
    stop_confirmation: TaskStopConfirmation | None = None


class ReferenceCheckDecision(BaseModel):
    """Blind verification verdict on a `--reference` frontier adoption proposal."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    reason: RequiredText


@dataclass(slots=True)
class _PublicationReviewRequest:
    """Request-scoped immutable candidate specs and verdict sink for one `verify_publication_batch` call."""

    specs: dict[str, PublicationCandidateSpec]
    conclusion_validator: ConclusionValidator | None
    verdict: PublicationCheck | None = None


@dataclass(slots=True)
class _ReferenceReviewRequest:
    """Request-scoped verdict sink for one `verify_reference_adoption` call."""

    decision: ReferenceCheckDecision | None = None


class CoordinatorAgent(BaseCoordinatorAgent):
    """Entry `Coordinator` for standalone `sidecar-checker` sessions."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.steer_checker,
                self.resume_workflow,
                self.stop_workflow,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> dict[str, int]:
        """Submit or update the standalone blind-verification task."""
        return await submit_lead_checker_task(
            task_submission,
            submission_file,
            workflow=workflow,
            role_guidance="Allocate `Checker` quota >= 1.",
        )

    async def steer_checker(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator verification focus note to `Checker`."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            workflow=workflow,
        )

    async def resume_workflow(self, *, workflow: SidecarCheckerWorkflow) -> dict[str, int]:
        """Resume a paused `sidecar-checker` session."""
        rev = await resume_pool_workflow(workflow)
        await workflow.activate_from_coordinator()
        return {"resumed_revision_number": rev.revision_number}

    async def stop_workflow(
        self,
        reason: str,
        *,
        finish_task: bool = False,
        workflow: SidecarCheckerWorkflow,
    ) -> dict[str, object]:
        """Pause or stop `sidecar-checker`."""
        return stop_pool_workflow(workflow, reason, finish_task=finish_task)


class CheckerAgent(BaseAgent):
    """Fresh-context cross-family blind reviewer for `--reference` adoption and candidate promotions."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge_bases = False
    allows_team_messaging = False
    turn_timeout_seconds = UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS
    turn_timeout_retry_limit = 0
    activity_kind = "reviewing"
    reference_tools = ExpectedToolCalls(
        step="check_reference_adoption",
        tools=frozenset({"submit_reference_check"}),
    )
    publication_tools = ExpectedToolCalls(
        step="check_publication",
        tools=frozenset({"submit_publication_check"}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> None:
        self.workflow = workflow
        self._review_lock = asyncio.Lock()
        self._active_publication_request: _PublicationReviewRequest | None = None
        self._active_reference_request: _ReferenceReviewRequest | None = None

        tools = [
            register_agent_tool(self.submit_reference_check),
            register_agent_tool(self.submit_publication_check),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose candidate exploration ID(s) under blind review in the active turn."""
        active_req = self._active_publication_request
        return tuple(active_req.specs) if active_req is not None else ()

    async def _prepare_fresh_blind_conversation(self) -> None:
        """Archive any prior transcript and guarantee a brand-new zero-history conversation UUID."""
        prior_conversation_id = str(getattr(self.agent_runtime, "conversation_id", "") or "")
        await self.reset_conversation()
        current_conversation_id = str(getattr(self.agent_runtime, "conversation_id", "") or "")
        if (
            prior_conversation_id and current_conversation_id == prior_conversation_id
        ) or self.observed_call_count != 0:
            await self.reset_conversation()

    def build_publication_verification_prompt(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        telemetry_header_override: str | None = None,
        local_operator_intent_path: Path | None = None,
        steering_feedback: str | None = None,
    ) -> str:
        """Assemble the de-primed blind-check prompt: principles -> raw evidence -> on-disk claim to falsify -> restated principles."""
        target_dir = self.workflow.resolve_target_session_dir()
        pool = self.workflow.effective_target_pool() or ExplorationPool(target_dir, read_only=True)
        rev = (
            self.workflow.attached_parent.task.current_task
            if self.workflow.attached_parent is not None
            else self.workflow.task.current_task
        )
        stop_conditions = (
            list(rev.task_submission.constraints.stop_conditions) if rev is not None else []
        )
        standards = ", ".join(
            f"`{p}`"
            for p in resolve_principle_paths(("code_review", "eval", "code_style", "ui_copy"))
        )
        task_file_line = (
            f"The task revision file is `{rev.revision_file_path.resolve()}`"
            if rev is not None
            else "No task revision file is persisted yet"
        )
        stops_txt = format_human_list(stop_conditions, empty="none declared", code=True)

        verification_ws_map = {
            s.exploration_id: s.verification_workspace
            for s in specs
            if s.verification_workspace is not None
        }
        header = (
            telemetry_header_override
            if telemetry_header_override is not None
            else build_checker_telemetry_header(
                target_dir,
                candidate_ids=[s.exploration_id for s in specs],
                verification_workspaces=verification_ws_map,
            )
        )
        ref_frame_items = collect_shared_reference_frame_paths(target_dir)
        candidate_entries: list[dict[str, object]] = []
        claims_dir = self.workflow.workflow_runtime_directory / "author_claims"
        claims_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        for spec in specs:
            item = pool.get(spec.exploration_id)
            item_dir = pool.item_directory(spec.exploration_id, item.name)
            checkout = (
                spec.verification_workspace
                if spec.verification_workspace is not None
                else (Path(item.code_workspace_path) if item.code_workspace_path else item_dir)
            )
            artifacts_dir = item_dir / "artifacts"
            mode_bits: list[str] = []
            if spec.is_baseline:
                mode_bits.append("baseline #0 calibration")
            if spec.publish:
                mode_bits.append("requesting milestone publication")
            if spec.is_finish:
                mode_bits.append("requesting whole-task finish sign-off")
            mode_txt = ", ".join(mode_bits) if mode_bits else "standard candidate promotion check"
            req_conds = format_human_list(
                spec.requested_adopted_conditions,
                empty="none (stepping-stone / infrastructure / external-floor parity candidate)",
                code=True,
            )
            claim_file = write_candidate_author_claim_file(claims_dir, spec=spec, item=item)
            diff_coords = collect_candidate_diff_coordinates(pool, item, checkout)
            artifacts_inventory = summarize_artifacts_inventory(artifacts_dir)
            candidate_entries.append(
                {
                    "exploration_id": spec.exploration_id,
                    "name": item.name,
                    "review_scope": mode_txt,
                    "requested_adopted_conditions": req_conds,
                    "checkout_path": checkout,
                    "parent_coordinates": diff_coords["parent_coordinates"],
                    "changed_files_summary": diff_coords["changed_files_summary"],
                    "changed_file_coordinates": diff_coords["changed_file_coordinates"],
                    "artifacts_dir": artifacts_dir,
                    "artifacts_inventory": artifacts_inventory,
                    "experiment_report_json_path": item_dir / "experiment_report.json",
                    "claim_file_path": claim_file,
                    "exploration_record_path": item_dir / item.exploration_record_path,
                    "knowledge_note_kind": (
                        spec.knowledge_note.kind if spec.knowledge_note is not None else ""
                    ),
                    "knowledge_note_rel_path": (
                        spec.knowledge_note.relative_path if spec.knowledge_note is not None else ""
                    ),
                }
            )
        primary_eid = specs[0].exploration_id if len(specs) == 1 else None
        return self.workflow.render_role_prompt(
            "checker/verify_publication.j2",
            {
                "target_session_directory": target_dir,
                "task_file_line": task_file_line,
                "operator_intent_path": operator_intent_file_path(target_dir),
                "local_operator_intent_path": local_operator_intent_path,
                "steering_feedback": steering_feedback,
                "stop_conditions_text": stops_txt,
                "standards_text": standards,
                "telemetry_header": header,
                "reference_frame_items": ref_frame_items,
                "candidate_entries": candidate_entries,
                "tool": "submit_publication_check",
            },
            exploration_id=primary_eid,
        )

    async def verify_publication_batch(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> PublicationCheck:
        """Run a fresh zero-context blind check on one or more candidate nodes.

        Serialized per-agent under `self._review_lock` with request-scoped `_PublicationReviewRequest`
        bindings and a brand-new conversation UUID on every call so concurrent blind checks can
        never overwrite `expected_ids` or bleed prior candidate context across turns.
        """
        async with self._review_lock:
            target_dir = self.workflow.resolve_target_session_dir()
            local_intent_path, steering_feedback = await self.workflow.acquire_steering_context(
                self,
                target_dir,
            )
            await self._prepare_fresh_blind_conversation()
            primary_eid = specs[0].exploration_id if len(specs) == 1 else None
            self.refresh_system_prompt(exploration_id=primary_eid)
            request = _PublicationReviewRequest(
                specs={s.exploration_id: s for s in specs},
                conclusion_validator=validate_conclusion_fn,
            )
            self._active_publication_request = request
            prior_bound = self.temporary_bound_node_ids
            self.temporary_bound_node_ids = tuple(
                s.exploration_id for s in specs if s.exploration_id != BASELINE_ID
            )
            try:
                verification_ws_map = {
                    s.exploration_id: s.verification_workspace
                    for s in specs
                    if s.verification_workspace is not None
                }
                precomputed_header = await asyncio.to_thread(
                    build_checker_telemetry_header,
                    target_dir,
                    candidate_ids=[s.exploration_id for s in specs],
                    verification_workspaces=verification_ws_map,
                )
                prompt = await asyncio.to_thread(
                    self.build_publication_verification_prompt,
                    specs,
                    telemetry_header_override=precomputed_header,
                    local_operator_intent_path=local_intent_path,
                    steering_feedback=steering_feedback,
                )
                ok = await self.request_submission(
                    prompt,
                    self.publication_tools,
                    retry_prompt=(
                        "Your visible blind-review analysis is already in context: call "
                        "`submit_publication_check` directly now without repeating your prose."
                    ),
                )
                if not ok or request.verdict is None:
                    raise AgentStepSubmissionError(
                        f"{self.get_full_name()} did not call `submit_publication_check`.",
                        agent=self,
                        step=self.publication_tools.step,
                    )
                await self.workflow.commit_consumed_steering_feedback(steering_feedback)
                return request.verdict
            finally:
                self.temporary_bound_node_ids = prior_bound
                if self._active_publication_request is request:
                    self._active_publication_request = None

    async def verify_reference_adoption(self, plan_summary: str) -> ReferenceCheckDecision:
        """Run a fresh zero-context blind check on a `--reference` adoption plan."""
        async with self._review_lock:
            target_dir = self.workflow.resolve_target_session_dir()
            local_intent_path, steering_feedback = await self.workflow.acquire_steering_context(
                self,
                target_dir,
            )
            await self._prepare_fresh_blind_conversation()
            self.refresh_system_prompt()
            request = _ReferenceReviewRequest()
            self._active_reference_request = request
            try:
                intent_path = operator_intent_file_path(target_dir)
                standards = ", ".join(
                    f"`{p}`" for p in resolve_principle_paths(("eval", "code_review", "oversight"))
                )
                telemetry_hdr = await asyncio.to_thread(build_checker_telemetry_header, target_dir)
                prompt = self.workflow.render_role_prompt(
                    "checker/verify_reference_adoption.j2",
                    {
                        "telemetry_header": telemetry_hdr,
                        "target_session_directory": target_dir,
                        "operator_intent_path": intent_path,
                        "local_operator_intent_path": local_intent_path,
                        "steering_feedback": steering_feedback,
                        "standards_text": standards,
                        "reference_frame_items": collect_shared_reference_frame_paths(target_dir),
                        "plan_summary": plan_summary,
                        "tool": "submit_reference_check",
                    },
                )
                ok = await self.request_submission(
                    prompt,
                    self.reference_tools,
                    retry_prompt=(
                        "Your visible analysis is already in context: call `submit_reference_check` "
                        "directly now without repeating your prose."
                    ),
                )
                if not ok or request.decision is None:
                    raise AgentStepSubmissionError(
                        f"{self.get_full_name()} did not call `submit_reference_check`.",
                        agent=self,
                        step=self.reference_tools.step,
                    )
                await self.workflow.commit_consumed_steering_feedback(steering_feedback)
                return request.decision
            finally:
                if self._active_reference_request is request:
                    self._active_reference_request = None

    def refresh_system_prompt(self, *, exploration_id: str | None = None) -> None:
        """Render `common/system.j2` + `checker/system.j2` across active overlay/parent prompt roots."""
        role_context = {"role_name": self.role_name}
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/system.j2",
                    role_context,
                    exploration_id=exploration_id,
                ),
                self.workflow.render_role_prompt(
                    "checker/system.j2",
                    role_context,
                    exploration_id=exploration_id,
                ),
            ]
        )
        self.update_system_prompt(prompt)

    async def submit_reference_check(
        self,
        *,
        approved: bool,
        reason: str,
    ) -> dict[str, object]:
        """Submit the blind verification decision for a `--reference` frontier adoption proposal."""
        self.require_tool_submission("submit_reference_check")
        active_req = self._active_reference_request
        if active_req is None:
            raise ToolError("No active `--reference` adoption check is bound on this Checker.")
        try:
            decision = ReferenceCheckDecision(approved=approved, reason=reason)
        except ValidationError as error:
            raise ToolError(str(error)) from error
        active_req.decision = decision
        return {"recorded": True, "approved": decision.approved}

    async def submit_publication_check(
        self,
        verdicts: list[PublicationVerdict],
        stop_confirmation: TaskStopConfirmation | None = None,
    ) -> dict[str, object]:
        """Submit blind verification verdicts (and optional whole-task `stop_confirmation`)."""
        self.require_tool_submission("submit_publication_check")
        active_req = self._active_publication_request
        if active_req is None:
            raise ToolError("No active publication verification batch is bound on this Checker.")
        try:
            check = PublicationCheck(verdicts=verdicts, stop_confirmation=stop_confirmation)
        except ValidationError as error:
            raise ToolError(str(error)) from error

        by_id = {v.exploration_item_id.strip(): v for v in check.verdicts}
        expected_ids = set(active_req.specs)
        if set(by_id) != expected_ids:
            raise ToolError(
                f"`verdicts` must cover exact candidate IDs {sorted(expected_ids)}, got {sorted(by_id)}."
            )

        target_dir = self.workflow.resolve_target_session_dir()
        pool = self.workflow.effective_target_pool() or ExplorationPool(target_dir, read_only=True)
        normalized_verdicts: list[PublicationVerdict] = []
        for cid, spec in active_req.specs.items():
            verdict = by_id[cid]
            for raw_path in verdict.inspected_primary_paths:
                if not Path(raw_path).expanduser().exists():
                    raise ToolError(
                        f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                    )
            effective_kind: RejectionKind = (
                "none"
                if verdict.approved
                else (
                    "premise_or_bloat"
                    if (verdict.invalidate_measurements or verdict.rejection_kind == "none")
                    else verdict.rejection_kind
                )
            )
            adopted = [c.strip() for c in verdict.adopted_conditions if c.strip()]
            if not verdict.approved or spec.is_baseline:
                adopted = []
            if verdict.approved and active_req.conclusion_validator is not None:
                item = pool.get(cid)
                try:
                    active_req.conclusion_validator(item, adopted, spec.publish, verdict.reason)
                except ValueError as error:
                    raise ToolError(str(error)) from error
            normalized_verdicts.append(
                verdict.model_copy(
                    update={
                        "exploration_item_id": cid,
                        "rejection_kind": effective_kind,
                        "adopted_conditions": adopted,
                    }
                )
            )

        if check.stop_confirmation is not None:
            if not any(v.approved for v in normalized_verdicts):
                raise ToolError(
                    "Cannot confirm `stop_confirmation` when no candidate was approved."
                )
            rev = (
                self.workflow.attached_parent.task.current_task
                if self.workflow.attached_parent is not None
                else self.workflow.task.current_task
            )
            allowed_stops = (
                list(rev.task_submission.constraints.stop_conditions) if rev is not None else []
            )
            if allowed_stops and check.stop_confirmation.stop_condition not in allowed_stops:
                raise ToolError(
                    f"`stop_confirmation.stop_condition` must match one of {allowed_stops!r}."
                )

        active_req.verdict = PublicationCheck(
            verdicts=normalized_verdicts,
            stop_confirmation=check.stop_confirmation,
        )
        return {"recorded": True, "count": len(normalized_verdicts)}


def write_candidate_author_claim_file(
    claims_dir: Path,
    *,
    spec: PublicationCandidateSpec,
    item: ExplorationItem,
) -> Path:
    """Persist untrusted author claim, reflection, and knowledge-note prose to disk outside Turn 1."""
    safe_id = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in spec.exploration_id)
    claim_path = (claims_dir / f"candidate-{safe_id or 'item'}.md").resolve()
    sections = [
        f"# Untrusted Author Submission to Falsify: Candidate `#{spec.exploration_id}` (`{item.name}`)",
        "",
        "Treat every statement below as an author hypothesis to test against complete source modules, "
        "raw `artifacts/`, and independent probe/holdout runs.",
        "",
        "## Author Claim Headline",
        spec.author_claim_headline.strip() or "(none supplied)",
    ]
    if spec.working_mode_reflection.strip():
        sections.extend(
            [
                "",
                "## Author Reference-Frame & Working-Mode Reflection",
                spec.working_mode_reflection.strip(),
            ]
        )
    if spec.knowledge_note is not None:
        sections.extend(
            [
                "",
                f"## Attached Knowledge Note Proposal (`{spec.knowledge_note.kind}` -> `{spec.knowledge_note.relative_path}`)",
                f"- Title: {spec.knowledge_note.title}",
                f"- Index summary: {spec.knowledge_note.summary}",
                "",
                spec.knowledge_note.body_markdown.strip(),
            ]
        )
    write_private_text(claim_path, "\n".join(sections).rstrip() + "\n")
    return claim_path


def collect_shared_reference_frame_paths(target_dir: Path) -> list[tuple[str, Path]]:
    """Return `(label, resolved_path)` pairs for existing shared reference-frame artifacts."""
    shared_dir = target_dir / "shared"
    found: list[tuple[str, Path]] = []
    for label, filename in SHARED_REFERENCE_FRAME_SPECS:
        candidate = shared_dir / filename
        if candidate.is_file():
            found.append((label, candidate.resolve()))
    return found


def provision_verification_workspace(
    sidecar_workspaces_dir: Path,
    source_workspace: Path,
    *,
    sequence_number: int,
    exploration_id: str,
) -> Path | None:
    """Create an isolated verification checkout `<sidecar>/workspaces/<n>-verify-node-<id>/`."""
    if not source_workspace.is_dir():
        return None
    target = (sidecar_workspaces_dir / f"{sequence_number}-verify-node-{exploration_id}").resolve()
    remove_provisioned_workspace(target)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    provision_workspace_checkout_readonly(source_workspace, target)
    return target
