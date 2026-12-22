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
from forersi.utils.research_fetch import build_research_mcp_tools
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
from forersi.workflow_runtimes.telemetry_header import build_zero_prose_telemetry_header
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workgroup import Workgroup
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
        self.pending_reference_decision: ReferenceCheckDecision | None = None
        self.pending_publication_check: PublicationCheck | None = None
        self.expected_candidate_specs: dict[str, PublicationCandidateSpec] = {}
        self.active_conclusion_validator: ConclusionValidator | None = None

        tools = [
            register_agent_tool(self.submit_reference_check),
            register_agent_tool(self.submit_publication_check),
            *build_research_mcp_tools(
                literature_dir=workflow.shared_cache.literature_dir,
                repos_dir=workflow.shared_cache.repos_dir,
            ),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose candidate exploration ID(s) under blind review in the active turn."""
        return tuple(self.expected_candidate_specs)

    def build_publication_verification_prompt(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        telemetry_header_override: str | None = None,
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

        # 1. Governing principles and verification charter first (before any metrics or claims).
        blocks = [
            f"Please run a fresh, zero-context blind verification on session `{target_dir}`. "
            f"{task_file_line}, the operator charter is at `{operator_intent_file_path(target_dir)}`, "
            f"declared whole-task stop conditions are {stops_txt}, and our verification standards on "
            f"disk are {standards}."
        ]

        # 2. Objective on-disk telemetry, shared reference frame, raw source checkouts, and artifacts/.
        header = (
            telemetry_header_override
            if telemetry_header_override is not None
            else build_zero_prose_telemetry_header(
                target_dir,
                candidate_ids=[s.exploration_id for s in specs],
            )
        )
        blocks.append(f"\n### Raw On-Disk Evidence & Source Checkouts (Inspect First)\n\n{header}")
        ref_frame_items = collect_shared_reference_frame_paths(target_dir)
        if ref_frame_items:
            blocks.append(
                "\nShared reference-frame files on disk (open and verify before touching author prose):"
            )
            for ref_label, ref_path in ref_frame_items:
                blocks.append(f"- {ref_label}: `{ref_path}`")

        falsification_entries: list[str] = []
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
            blocks.append(
                f"\n### Candidate `#{spec.exploration_id}`: `{item.name}` (Raw Evidence Paths)\n"
                f"- Review scope: {mode_txt}; requested `adopted_conditions`: {req_conds}\n"
                f"- Isolated source checkout to read in full (with upstream callers and downstream consumers): `{checkout}`\n"
                f"- Raw `artifacts/` directory (ground truth for `#0` parity, convergence, and output distributions): `{artifacts_dir}`\n"
                f"- Experiment report JSON: `{item_dir / 'experiment_report.json'}`"
            )

            claim_file = write_candidate_author_claim_file(claims_dir, spec=spec, item=item)
            note_clause = (
                f"; includes attached `{spec.knowledge_note.kind}` knowledge note proposal "
                f"`{spec.knowledge_note.relative_path}` to verify for primary-artifact grounding "
                "before setting `approve_knowledge_note`"
                if spec.knowledge_note is not None
                else ""
            )
            falsification_entries.append(
                f"- Candidate `#{spec.exploration_id}` (`{item.name}`): author claim & reflection "
                f"stored on disk at `{claim_file}`{note_clause}; author working record at "
                f"`{item_dir / item.exploration_record_path}`."
            )

        # 3. Untrusted author claim on disk last, framed explicitly as hypotheses to test and falsify.
        blocks.append(
            "\n### Untrusted Author Claims on Disk to Falsify (Open Only After Raw Inspection)\n"
            "Author prose is deliberately kept on disk rather than inlined above so it cannot "
            "prime your reading of the code or raw measurements. Only after you have inspected "
            "`shared/operator_intent.md`, the shared reference-frame files, complete post-edit "
            "source modules (and their callers/consumers), and raw `artifacts/` (and run any "
            "independent probes, unseen salts, or holdout checks required by `shared/operator_intent.md`), "
            "open the author files below and treat every claim as a hypothesis to test and falsify:\n"
            + "\n".join(falsification_entries)
        )

        # 4. Restate the core blind-verification principles at the end before verdict submission.
        blocks.append(
            "\n### Closing Verification Principles & Verdict Contract (Restated)\n"
            "Keep these blind-review principles front of mind as you decide and call "
            "`submit_publication_check`:\n"
            "1. Never judge from `git diff` hunks or summary scalars alone: use `git diff` only "
            "to locate touched files, read complete post-edit modules plus upstream callers and "
            "downstream consumers (checking single-owner state, official target-framework idioms, call-chain wiring, and zero shallow single-caller "
            "wrappers or unit-test/trial-remnant bloat), read full rendered prompts or doc chapters "
            "outside the diff when touched, and unpack raw `artifacts/` behavior distributions and "
            "logs alongside independent boundary/holdout probes mandated by `shared/operator_intent.md`.\n"
            "2. Anchor on real user value (`Effectiveness × Efficiency ÷ Cost`) against the full "
            "external reference frame: verify 100% `#0` workload parity and judge distance to `#0`, "
            "permissible external floors, and declared leaderboard/target ceilings. With "
            "`adopted_conditions=[]`, approve clean external-floor reproductions, verified "
            "evaluation tooling, pure behavior-preserving cleanup refactors, or cleanly converged "
            "foundations in a genuinely different approach or reusable component stage whose raw "
            "`artifacts/` show healthy behavior and clear ceiling or synthesis value (never "
            "half-trained runs or same-approach regressions).\n"
            "3. Classify rejections honestly: reject with `rejection_kind='premise_or_bloat'` "
            "(never `'prose_only'`) any candidate that bypasses a known stronger permissible "
            "external floor to reinvent a weak wheel, cuts training or optimization short far below "
            "target, leaves wrapper/unit-test/dead-code bloat, drops charter requirements on "
            "`publish=true` / `is_finish=true`, or hides degenerate output behavior or silent "
            "fallbacks behind a scalar gain over `#0`. Reserve `'prose_only'` strictly for valid, "
            "clean implementations whose conclusion wording overstated a minor detail.\n"
            "4. Speak openly and submit in the same turn: in this single assistant response, "
            "explain your full reasoning openly in natural visible prose (zero sentence caps or "
            "rigid five-heading templates), covering the governing principles and official idioms "
            "applied, what you verified firsthand across complete modules, probes, and raw "
            "`artifacts/`, how the candidate stands against `#0`, external floors, target ceilings, "
            "and remaining session budget, and whether each author claim held up or was falsified, "
            "and invoke `submit_publication_check` at the end of this same response (passing "
            "concise structured `independent_reconstruction` and `reason` summaries rather than "
            "copy-pasting the entire visible reply a second time)."
        )
        return "\n".join(blocks)

    async def verify_publication_batch(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> PublicationCheck:
        """Run a fresh zero-context blind check on one or more candidate nodes.

        Called by `AttachedCheckerSidecar.review_publication` or standalone `SidecarCheckerWorkflow`.
        Clears expected candidate bindings deterministically in `finally` even if cancelled:

            reset_conversation() + refresh_system_prompt(exploration_id)
                --> build_publication_verification_prompt() (zero-prose header + reference frame + artifacts)
                --> request_submission(submit_publication_check)
                    +-- approved --> validate conclusion hook & optional stop_confirmation
                    +-> rejected --> classify premise_or_bloat vs prose_only
        """
        await self.reset_conversation()
        primary_eid = specs[0].exploration_id if len(specs) == 1 else None
        self.refresh_system_prompt(exploration_id=primary_eid)
        self.pending_publication_check = None
        self.expected_candidate_specs = {s.exploration_id: s for s in specs}
        self.active_conclusion_validator = validate_conclusion_fn
        target_dir = self.workflow.resolve_target_session_dir()
        precomputed_header = await asyncio.to_thread(
            build_zero_prose_telemetry_header,
            target_dir,
            candidate_ids=[s.exploration_id for s in specs],
        )
        prompt = self.build_publication_verification_prompt(
            specs,
            telemetry_header_override=precomputed_header,
        )
        prior_bound = self.temporary_bound_node_ids
        self.temporary_bound_node_ids = tuple(
            s.exploration_id for s in specs if s.exploration_id != BASELINE_ID
        )
        try:
            ok = await self.request_submission(
                prompt,
                self.publication_tools,
                retry_prompt=(
                    "Your visible blind-review analysis is already in context: call "
                    "`submit_publication_check` directly now without repeating your prose."
                ),
            )
            if not ok or self.pending_publication_check is None:
                raise RuntimeError(
                    f"{self.get_full_name()} did not call `submit_publication_check`."
                )
            return self.pending_publication_check
        finally:
            self.temporary_bound_node_ids = prior_bound
            self.expected_candidate_specs = {}
            self.active_conclusion_validator = None

    async def verify_reference_adoption(self, plan_summary: str) -> ReferenceCheckDecision:
        """Run a fresh zero-context blind check on a `--reference` adoption plan."""
        await self.reset_conversation()
        self.refresh_system_prompt()
        self.pending_reference_decision = None
        target_dir = self.workflow.resolve_target_session_dir()
        intent_path = operator_intent_file_path(target_dir)
        standards = ", ".join(
            f"`{p}`" for p in resolve_principle_paths(("eval", "code_review", "oversight"))
        )
        ref_frame_lines = "".join(
            f"- {label}: `{path}`\n"
            for label, path in collect_shared_reference_frame_paths(target_dir)
        )
        telemetry_hdr = await asyncio.to_thread(build_zero_prose_telemetry_header, target_dir)
        prompt = (
            f"{telemetry_hdr}\n\n"
            f"Please run a fresh, zero-context blind check on the proposed `--reference` frontier "
            f"adoption plan for session `{target_dir}` (operator charter: `{intent_path}`; "
            f"standards on disk: {standards}).\n"
            f"{ref_frame_lines}\n"
            f"{plan_summary}\n\n"
            "Open the referenced primary checkouts, raw measurements, and task constraints directly "
            "on disk to confirm workload and invariant compatibility. In this same assistant "
            "response, explain what you verified openly in visible prose and invoke "
            "`submit_reference_check` at the end of the turn."
        )
        ok = await self.request_submission(
            prompt,
            self.reference_tools,
            retry_prompt=(
                "Your visible analysis is already in context: call `submit_reference_check` "
                "directly now without repeating your prose."
            ),
        )
        if not ok or self.pending_reference_decision is None:
            raise RuntimeError(f"{self.get_full_name()} did not call `submit_reference_check`.")
        return self.pending_reference_decision

    def refresh_system_prompt(self, *, exploration_id: str | None = None) -> None:
        """Render `common/system.j2` + `checker/system.j2` across active overlay/parent prompt roots."""
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/system.j2", exploration_id=exploration_id),
                self.workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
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
        try:
            decision = ReferenceCheckDecision(approved=approved, reason=reason)
        except ValidationError as error:
            raise ToolError(str(error)) from error
        self.pending_reference_decision = decision
        return {"recorded": True, "approved": decision.approved}

    async def submit_publication_check(
        self,
        verdicts: list[PublicationVerdict],
        stop_confirmation: TaskStopConfirmation | None = None,
    ) -> dict[str, object]:
        """Submit blind verification verdicts (and optional whole-task `stop_confirmation`)."""
        self.require_tool_submission("submit_publication_check")
        try:
            check = PublicationCheck(verdicts=verdicts, stop_confirmation=stop_confirmation)
        except ValidationError as error:
            raise ToolError(str(error)) from error

        by_id = {v.exploration_item_id.strip(): v for v in check.verdicts}
        expected_ids = set(self.expected_candidate_specs)
        if set(by_id) != expected_ids:
            raise ToolError(
                f"`verdicts` must cover exact candidate IDs {sorted(expected_ids)}, got {sorted(by_id)}."
            )

        target_dir = self.workflow.resolve_target_session_dir()
        pool = self.workflow.effective_target_pool() or ExplorationPool(target_dir, read_only=True)
        normalized_verdicts: list[PublicationVerdict] = []
        for cid, spec in self.expected_candidate_specs.items():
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
            if verdict.approved and self.active_conclusion_validator is not None:
                item = pool.get(cid)
                try:
                    self.active_conclusion_validator(item, adopted, spec.publish, verdict.reason)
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

        self.pending_publication_check = PublicationCheck(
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
