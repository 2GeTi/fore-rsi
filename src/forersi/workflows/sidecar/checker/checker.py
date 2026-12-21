# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Fresh-context blind `CheckerAgent`, Zero-Prose verification prompts, and verdict schemas."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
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
        description="1-line index summary stating applicability boundaries."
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
            "Independent summary stating: (1) the governing review/domain principles re-read and "
            "applied; (2) what actually changed across complete post-edit source files, upstream "
            "callers, downstream consumers, and rendered prompts/docs (never from `git diff` hunks "
            "alone); and (3) what raw runtime outputs (`artifacts/`, step-by-step or "
            "sample-by-sample actual behavior distributions, and raw logs) showed relative to `#0`, "
            "external floors, and target ceilings."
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

    def build_publication_verification_prompt(
        self,
        specs: Sequence[PublicationCandidateSpec],
    ) -> str:
        """Assemble the zero-prose blind-check prompt including shared reference-frame paths and raw artifact bindings."""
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

        header = build_zero_prose_telemetry_header(
            target_dir,
            candidate_ids=[s.exploration_id for s in specs],
        )
        task_file_line = (
            f"The task revision file is `{rev.revision_file_path.resolve()}`"
            if rev is not None
            else "No task revision file is persisted yet"
        )
        stops_txt = format_human_list(stop_conditions, empty="none declared", code=True)
        blocks = [
            header,
            f"\nPlease run a fresh, zero-context blind verification on session `{target_dir}`. "
            f"{task_file_line}, the operator charter is at `{operator_intent_file_path(target_dir)}`, "
            f"declared whole-task stop conditions are {stops_txt}, and our verification standards on "
            f"disk are {standards}.",
        ]
        ref_frame_items = collect_shared_reference_frame_paths(target_dir)
        if ref_frame_items:
            blocks.append(
                "Shared reference-frame files to open and check before reading author claims:"
            )
            for ref_label, ref_path in ref_frame_items:
                blocks.append(f"- {ref_label}: `{ref_path}`")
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
            reflection_line = (
                f"\n- Author's reflection to cross-check against raw files AFTER your own inspection: "
                f"{spec.working_mode_reflection}"
                if spec.working_mode_reflection.strip()
                else ""
            )
            blocks.append(
                f"\n### Candidate `#{spec.exploration_id}`: `{item.name}`\n"
                f"- Review scope: {mode_txt}; requested `adopted_conditions`: {req_conds}\n"
                f"- Isolated checkout to inspect first: `{checkout}`\n"
                f"- Raw `artifacts/` directory (ground truth for parity, convergence, and output behavior): `{artifacts_dir}`\n"
                f"- Experiment report JSON: `{item_dir / 'experiment_report.json'}`\n"
                f"- Author working record (open only AFTER reading raw code and `artifacts/`): `{item_dir / item.exploration_record_path}`\n"
                f"- Author's claim to test and falsify AFTER your raw inspection: {spec.author_claim_headline}"
                f"{reflection_line}"
            )
            if spec.knowledge_note is not None:
                blocks.append(
                    f"- Attached knowledge note proposal (`{spec.knowledge_note.kind}` -> "
                    f"`{spec.knowledge_note.relative_path}`), verify primary-artifact grounding and "
                    "signal-to-noise before setting `approve_knowledge_note`:\n"
                    f"{spec.knowledge_note.body_markdown}"
                )

        blocks.append(
            "\nHow to run this check: use `git diff` strictly to locate which files changed, and "
            "never judge from diff hunks alone. Read the complete post-edit source modules on disk "
            "together with their upstream callers and downstream consumers (checking single-owner "
            "state, call-chain wiring, and dead code), read full rendered prompts or doc chapters "
            "outside the diff when touched, verify 100% `#0` workload parity and shared reference-frame "
            "anchors, and open raw `artifacts/` logs and step-by-step/sample-by-sample output "
            "distributions BEFORE weighing the author's claim or reflection. Write a clear, candid "
            "reply and record in `independent_reconstruction` and `reason`: (1) the governing "
            "principles you applied, (2) what you verified firsthand across complete modules and "
            "raw `artifacts/`, and (3) how the result stands against `#0`, external floors, and "
            "target ceilings. Approve clean external-floor reproductions, verified evaluation "
            "infrastructure, or verified dead-path decomposition stepping stones with "
            "`adopted_conditions=[]`. Reject with `'premise_or_bloat'` (never `'prose_only'`) any "
            "candidate that ignores a known stronger permissible external floor to reinvent a weak "
            "wheel, cuts training short far below target, leaves trial remnants or wrapper/unit-test "
            "bloat, or hides degenerate output behavior or silent fallback behind a scalar delta over "
            "`#0`. Reserve `'prose_only'` strictly for clean, valid implementations whose conclusion "
            "wording overstated a minor detail. When ready, call `submit_publication_check`."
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
        prompt = self.build_publication_verification_prompt(specs)
        prior_bound = self.temporary_bound_node_ids
        self.temporary_bound_node_ids = tuple(
            s.exploration_id for s in specs if s.exploration_id != BASELINE_ID
        )
        try:
            ok = await self.request_submission(
                prompt,
                self.publication_tools,
                retry_prompt=(
                    "Please give a brief summary reply if you have not already, then submit your "
                    "blind review verdict via `submit_publication_check`."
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
        prompt = (
            f"{build_zero_prose_telemetry_header(target_dir)}\n\n"
            f"Please run a fresh, zero-context blind check on the proposed `--reference` frontier "
            f"adoption plan for session `{target_dir}` (operator charter: `{intent_path}`; "
            f"standards on disk: {standards}).\n"
            f"{ref_frame_lines}\n"
            f"{plan_summary}\n\n"
            "Open the referenced primary checkouts, raw measurements, and task constraints directly "
            "on disk to confirm workload and invariant compatibility, write a clear brief reply "
            "with what you verified, and call `submit_reference_check`."
        )
        ok = await self.request_submission(
            prompt,
            self.reference_tools,
            retry_prompt=(
                "Please give a brief summary reply if needed and submit your verdict via "
                "`submit_reference_check`."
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
