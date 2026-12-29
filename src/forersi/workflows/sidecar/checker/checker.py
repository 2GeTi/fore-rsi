# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Fresh-context blind `CheckerAgent`, Zero-Prose verification prompts, and verdict schemas."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage.saved_transcript import list_saved_member_transcript_files
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.utils.prompt_renderer import format_human_list
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.evaluation.ladder import private_eval_directory_for_item
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentReportSubmission,
    validate_local_evidence,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
from forersi.workflow_runtimes.exploration_pool.lead_tools import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import operator_intent_file_path
from forersi.workflow_runtimes.exploration_pool.task_submission import (
    SubmissionFileInput,
    TaskSubmissionInput,
)
from forersi.workflow_runtimes.handoffs.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.knowledge.probes import (
    build_probe_shell_environment,
    resolve_knowledge_probe_python,
    verified_approved_card_subset_tree,
    verify_knowledge_turn_precheck,
)
from forersi.workflow_runtimes.knowledge.publication import (
    KnowledgeTurnDiff,
    card_key_for_knowledge_rel,
    cleanup_knowledge_bytecode_artifacts,
    compute_knowledge_tree_digest,
    snapshot_knowledge_files,
)
from forersi.workflow_runtimes.knowledge.store import (
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    INDEX_FILENAME,
    LOCAL_OVERLAY_SNAPSHOT_PREFIX,
    resolve_knowledge_tree_visibility,
)
from forersi.workflow_runtimes.monitoring.member_tool_counts import count_member_tool_breakdown
from forersi.workflow_runtimes.monitoring.session_monitor import resolve_inspected_primary_path
from forersi.workflow_runtimes.monitoring.status_header import build_checker_header
from forersi.workflow_runtimes.monitoring.transcript_cursor import READ_TOOL_TOKENS
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.change_summary import collect_candidate_diff_coordinates
from forersi.workflow_runtimes.workspaces.diff_format import summarize_artifacts_inventory
from forersi.workflow_runtimes.workspaces.provisioning import (
    provision_workspace_checkout_readonly,
    remove_provisioned_workspace,
)

if TYPE_CHECKING:
    from .workflow import SidecarCheckerWorkflow

type RejectionKind = Literal["none", "prose_only", "premise_or_bloat"]
type KnowledgeReviewMode = Literal["live", "distill", "survey"]
type ConclusionValidator = Callable[[ExplorationItem, bool, str], None]

__all__ = [
    "CHECKER_SOFT_WRAPUP_RATIO",
    "TIMEOUT_DIAGNOSTICS_DIR_NAME",
    "UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS",
    "CheckerAgent",
    "ConclusionValidator",
    "CoordinatorAgent",
    "KnowledgeCheckVerdict",
    "KnowledgeReviewMode",
    "KnowledgeReviewSpec",
    "PublicationCandidateSpec",
    "PublicationCheck",
    "PublicationVerdict",
    "ReferenceCheckDecision",
    "RejectionKind",
    "TaskStopConfirmation",
    "collect_shared_reference_frame_paths",
    "extract_inspected_file_clues",
    "provision_verification_workspace",
]

UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS = 1800.0
CHECKER_SOFT_WRAPUP_RATIO = 0.75
TIMEOUT_DIAGNOSTICS_DIR_NAME = "timeout_diagnostics"
_MAX_TIMEOUT_FILE_CLUES = 64

SHARED_REFERENCE_FRAME_SPECS: tuple[tuple[str, str], ...] = (
    ("Target bottleneck & capability-probe profile", "target_profile.md"),
    ("Calibrated external reference landmarks", "reference_landmarks.json"),
    ("Verified execution environment & canonical evaluation runbook", "experiment_runbook.md"),
)


@dataclass(frozen=True, slots=True)
class PublicationCandidateSpec:
    """Immutable inputs describing one candidate node submitted for blind `Checker` sign-off."""

    exploration_id: str
    is_baseline: bool
    publish: bool
    is_finish: bool
    author_claim_headline: str
    verification_workspace: Path | None = None


@dataclass(frozen=True, slots=True)
class KnowledgeReviewSpec:
    """Immutable inputs describing one staged `knowledge-1` turn submitted for blind `Checker` review."""

    mode: KnowledgeReviewMode
    target_knowledge_dir: Path
    turn_diff: KnowledgeTurnDiff
    author_summary: str
    evidence_paths: tuple[Path, ...] = ()
    dossier_path: Path | None = None
    overlay_knowledge_dir: Path | None = None
    published_target_knowledge_dir: Path | None = None
    published_overlay_knowledge_dir: Path | None = None
    visibility: Literal["auto", "public", "private", "session"] = "auto"
    verified_tree_digest: str = ""
    verified_executed_probes: tuple[str, ...] = ()
    task_env: Mapping[str, str] | None = None
    working_directory: Path | None = None
    target_session_dir: Path | None = None
    on_verdict_submitted: Callable[[KnowledgeCheckVerdict], None] | None = None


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
    invalidate_measurements: bool = False
    warm_state_hygiene_verified: bool | None = Field(
        default=None,
        description=(
            "Set `True` when approving a non-`#0` `warm_reuse` or `hot_reload` candidate after "
            "verifying `warm_state_hygiene` (resident cache/KV flush, zero `cached_hit_residual`, "
            "and workload output conservation) in `experiment_report.json` and raw `artifacts/`."
        ),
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


class KnowledgeCheckVerdict(BaseModel):
    """Blind verification verdict on a `knowledge-1` add/edit/merge/delete turn."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    approved_cards: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Optional `<category>/<slug>.md` card paths approved in a multi-card batch. "
            "Leave empty when `approved=True` to approve all touched cards, or pass alongside "
            "`approved=False` and `rejected_cards` for partial-batch publication."
        ),
    )
    rejected_cards: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Optional `<category>/<slug>.md` card paths rejected in a multi-card batch "
            "(must be empty when `approved=True`)."
        ),
    )
    inspected_primary_paths: list[RequiredText] = Field(min_length=1)
    independent_reconstruction: RequiredText = Field(
        description=(
            "Concise summary of the primary artifacts, task/evaluator source, or evaluation logs "
            "spot-checked on disk (especially behind core negative or domain-rule claims), whether "
            "negative bounds stayed properly conditional without universal-impossibility overreach, "
            "whether Sections 4-6 and prose craft met `code_quality.md` and `ui_and_copy.md`, and "
            "whether any disproved existing cards were revised or deleted accurately."
        )
    )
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


@dataclass(slots=True)
class _KnowledgeReviewRequest:
    """Request-scoped spec and verdict sink for one `verify_knowledge_turn` call."""

    spec: KnowledgeReviewSpec
    verdict: KnowledgeCheckVerdict | None = None
    probe_precheck_error: str = ""
    executed_companion_probes: tuple[str, ...] = ()
    verified_tree_digest: str = ""
    resolved_probe_python: str = ""
    effective_visibility: Literal["public", "private", "session"] = "private"
    touched_cards: tuple[str, ...] = ()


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
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        target_session: str | None = None,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> dict[str, object]:
        """Submit or update the standalone blind-verification task and validate `target_session`."""
        resolved_target = workflow.validate_standalone_target_session(
            explicit_target=target_session,
            task_submission=task_submission,
            submission_file=submission_file,
        )
        if resolved_target is not None:
            workflow.checkpoint.target_session = str(resolved_target)
        result = await submit_lead_checker_task(
            task_submission,
            submission_file,
            workflow=workflow,
            role_guidance="Allocate `Checker` quota >= 1.",
        )
        if resolved_target is not None:
            return {**result, "target_session": str(resolved_target)}
        return dict(result)

    async def steer_checker(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        urgent: bool = False,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator verification focus note to `Checker` (queued by default; set `urgent=True` to preempt)."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            urgent=urgent,
            workflow=workflow,
        )


class CheckerAgent(BaseAgent):
    """Fresh-context cross-family blind reviewer for `--reference` adoption and candidate promotions."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge = False
    allows_team_messaging = False
    workspace_permission = "read_exec"
    turn_timeout_seconds = UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS
    turn_timeout_retry_limit = 0
    turn_soft_wrapup_ratio = CHECKER_SOFT_WRAPUP_RATIO
    activity_kind = "reviewing"
    reference_tools = ExpectedToolCalls(
        step="check_reference_adoption",
        tools=frozenset({"submit_reference_check"}),
    )
    publication_tools = ExpectedToolCalls(
        step="check_publication",
        tools=frozenset({"submit_publication_check"}),
    )
    knowledge_tools = ExpectedToolCalls(
        step="check_knowledge",
        tools=frozenset({"submit_knowledge_check"}),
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
        self._active_knowledge_request: _KnowledgeReviewRequest | None = None

        tools = [
            register_agent_tool(self.submit_reference_check),
            register_agent_tool(self.submit_publication_check),
            register_agent_tool(self.submit_knowledge_check),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose candidate exploration ID(s) under blind review in the active turn."""
        active_req = self._active_publication_request
        return tuple(active_req.specs) if active_req is not None else ()

    def is_knowledge_review_usage(self) -> bool:
        """Attribute active `check_knowledge` blind-review turns to knowledge spend accounting."""
        return self._active_knowledge_request is not None

    def build_soft_timeout_wrapup_message(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
    ) -> str | None:
        """Compose a gentle non-destructive wrap-up reminder near the Checker wall-clock timeout."""
        remaining = max(0, round(timeout_seconds - elapsed_seconds))
        elapsed_int = max(0, round(elapsed_seconds))
        timeout_int = max(1, round(timeout_seconds))
        if self._active_publication_request is not None or step == self.publication_tools.step:
            tool_name = "submit_publication_check"
            ids = sorted(self._active_publication_request.specs) if self._active_publication_request else []
            target_clause = (
                f" for candidate(s) {', '.join(f'`#{cid}`' for cid in ids)}" if ids else ""
            )
        elif self._active_knowledge_request is not None or step == self.knowledge_tools.step:
            tool_name = "submit_knowledge_check"
            target_clause = (
                f" for `{self._active_knowledge_request.spec.target_knowledge_dir}`"
                if self._active_knowledge_request is not None
                else ""
            )
        elif self._active_reference_request is not None or step == self.reference_tools.step:
            tool_name = "submit_reference_check"
            target_clause = " for the `--reference` adoption plan"
        else:
            return None
        return (
            f"Time budget notice ({elapsed_int}s/{timeout_int}s elapsed, ~{remaining}s remaining "
            f"before hard turn timeout): stop expanding new deep-dive reads{target_clause} and "
            f"converge now based on the primary code, raw `artifacts/`, and probes you have already "
            f"verified. If a critical verification check could not finish in time, state that gap "
            f"honestly and reject rather than letting the review time out without a verdict, then "
            f"call `{tool_name}` promptly."
        )

    def record_turn_timeout_diagnostic(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
        soft_wrapup_sent: bool,
    ) -> Path | None:
        """Persist a structured JSON diagnostic summary when a blind Checker review hits hard timeout."""
        now_utc = datetime.now(UTC)
        calls = self.active_step_calls
        submitted_tools = sorted(calls.successful_tools) if calls is not None else []
        transcript_paths: list[Path] = []
        seen_paths: set[Path] = set()
        for raw_path in (
            *self.agent_runtime.conversation_files(),
            *list_saved_member_transcript_files(
                self.workflow.session_directory,
                self.workgroup.workgroup_name,
                self.agent_name,
            ),
        ):
            resolved = raw_path.expanduser().resolve()
            if resolved not in seen_paths and resolved.is_file():
                seen_paths.add(resolved)
                transcript_paths.append(resolved)

        tool_calls_total = self.base_workflow.member_tool_call_counts.get(self.get_full_name(), 0)
        non_mcp_tool_calls = tool_calls_total
        try:
            disk_total, disk_non_mcp = count_member_tool_breakdown(
                self.workflow.session_directory,
                self.workgroup.workgroup_name,
                self.agent_name,
                active_files=transcript_paths,
            )
            if disk_total > 0:
                tool_calls_total = max(tool_calls_total, disk_total)
                non_mcp_tool_calls = disk_non_mcp
        except (OSError, ValueError) as error:
            logger.warning(
                "Could not compute tool breakdown for timed-out Checker {}: {}",
                self.get_full_name(),
                error,
            )

        inspected_clues = extract_inspected_file_clues(transcript_paths)
        target_summary: dict[str, object] = {
            "review_kind": "unknown",
            "target_session_directory": str(self.workflow.resolve_target_session_dir()),
        }
        if self._active_publication_request is not None:
            target_summary.update(
                {
                    "review_kind": "publication",
                    "candidate_ids": list(self._active_publication_request.specs),
                    "verification_workspaces": {
                        cid: str(spec.verification_workspace)
                        for cid, spec in self._active_publication_request.specs.items()
                        if spec.verification_workspace is not None
                    },
                }
            )
        elif self._active_knowledge_request is not None:
            kb_spec = self._active_knowledge_request.spec
            target_summary.update(
                {
                    "review_kind": "knowledge",
                    "mode": kb_spec.mode,
                    "target_knowledge_dir": str(kb_spec.target_knowledge_dir),
                    "added": list(kb_spec.turn_diff.added),
                    "modified": list(kb_spec.turn_diff.modified),
                    "removed": list(kb_spec.turn_diff.removed),
                }
            )
        elif self._active_reference_request is not None:
            target_summary["review_kind"] = "reference"

        payload: dict[str, object] = {
            "timestamp_utc": now_utc.isoformat(),
            "checker": self.get_full_name(),
            "harness": self.agent_runtime.harness_name,
            "model": self.agent_runtime.agent_config.model,
            "step": step,
            "elapsed_seconds": round(max(0.0, float(elapsed_seconds)), 3),
            "timeout_seconds": round(max(0.0, float(timeout_seconds)), 3),
            "soft_wrapup_sent": bool(soft_wrapup_sent),
            "observed_call_count": self.observed_call_count,
            "tool_calls_total": tool_calls_total,
            "non_mcp_tool_calls": non_mcp_tool_calls,
            "submitted_tools": submitted_tools,
            "target": target_summary,
            "inspected_file_clues": list(inspected_clues),
            "transcript_paths": [str(p) for p in transcript_paths],
        }

        diag_dir = self.workflow.workflow_runtime_directory / TIMEOUT_DIAGNOSTICS_DIR_NAME
        safe_agent = (
            "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in self.agent_name)
            or "checker"
        )
        safe_step = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in step) or "review"
        stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
        diag_path = (diag_dir / f"{stamp}-{safe_agent}-{safe_step}.json").resolve()
        serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        try:
            diag_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(diag_path, serialized)
        except OSError as error:
            logger.warning(
                "Failed to persist Checker timeout diagnostic at {}: {}",
                diag_path,
                error,
            )
            return None

        logger.warning(
            "Persisted Checker timeout diagnostic for {} ({:.0f}s/{:.0f}s, {} tool calls, {} inspected file clues) to {}",
            self.get_full_name(),
            elapsed_seconds,
            timeout_seconds,
            tool_calls_total,
            len(inspected_clues),
            diag_path,
        )
        return diag_path

    def on_turn_timeout_diagnostic_recorded(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
        diagnostic_path: Path | None,
    ) -> None:
        """Publish `latest.json` and wake attached Watchdog once a real timeout is confirmed."""
        _ = timeout_seconds
        if diagnostic_path is None:
            return
        latest_path = (diagnostic_path.parent / "latest.json").resolve()
        try:
            write_private_text(latest_path, diagnostic_path.read_text(encoding="utf-8"))
        except OSError as error:
            logger.warning(
                "Failed to update Checker latest timeout diagnostic at {}: {}",
                latest_path,
                error,
            )
        attached_parent = self.workflow.attached_parent
        notify_fn = (
            getattr(attached_parent, "request_watchdog_review", None)
            if attached_parent is not None
            else None
        )
        if callable(notify_fn):
            notify_fn(
                f"checker_turn_timeout(checker={self.get_full_name()},step={step},"
                f"elapsed={round(elapsed_seconds)}s,diagnostic={diagnostic_path})",
                urgent=True,
            )

    async def _prepare_fresh_blind_conversation(self) -> None:
        """Archive any prior transcript and guarantee a brand-new zero-history conversation UUID."""
        self.clear_pending_inbox()
        prior_conversation_id = str(getattr(self.agent_runtime, "conversation_id", "") or "")
        await self.reset_conversation()
        current_conversation_id = str(getattr(self.agent_runtime, "conversation_id", "") or "")
        if (
            prior_conversation_id and current_conversation_id == prior_conversation_id
        ) or self.observed_call_count != 0:
            await self.reset_conversation()
        self.clear_pending_inbox()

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
            else build_checker_header(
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
            private_eval_dir = private_eval_directory_for_item(target_dir, spec.exploration_id)
            mode_bits: list[str] = []
            if spec.is_baseline:
                mode_bits.append("baseline #0 calibration")
            if spec.publish:
                mode_bits.append("requesting milestone publication")
            if spec.is_finish:
                mode_bits.append("requesting whole-task finish sign-off")
            mode_txt = ", ".join(mode_bits) if mode_bits else "standard candidate promotion check"
            claim_file = write_candidate_author_claim_file(
                claims_dir,
                spec=spec,
                item=item,
                agent_name=self.agent_name,
            )
            diff_coords = collect_candidate_diff_coordinates(pool, item, checkout)
            artifacts_inventory = summarize_artifacts_inventory(artifacts_dir)
            private_eval_inventory = (
                summarize_artifacts_inventory(private_eval_dir)
                if private_eval_dir.is_dir()
                else ()
            )
            report_json_path = item_dir / EXPERIMENT_REPORT_FILENAME
            eff_exec_mode = item.execution_mode or ""
            warm_hygiene_summary = ""
            if report_json_path.is_file():
                with suppress(OSError, ValueError):
                    rep_sub = ExperimentReportSubmission.model_validate_json(
                        report_json_path.read_text(encoding="utf-8")
                    )
                    if rep_sub.execution_mode:
                        eff_exec_mode = rep_sub.execution_mode
                    if rep_sub.warm_state_hygiene is not None:
                        hyg = rep_sub.warm_state_hygiene
                        surfaces = (
                            ", ".join(f"`{s}`" for s in hyg.flushed_surfaces)
                            or "none (stateless)"
                        )
                        warm_hygiene_summary = (
                            f"flushed {surfaces}, residual `{hyg.cached_hit_residual:g}`, "
                            f"workload `{hyg.observed_workload_units:g}/{hyg.expected_workload_units:g}` "
                            f"`{hyg.workload_unit}` (evidence `{hyg.evidence}`)"
                        )
            candidate_entries.append(
                {
                    "exploration_id": spec.exploration_id,
                    "name": item.name,
                    "review_scope": mode_txt,
                    "checkout_path": checkout,
                    "is_isolated_checkout": spec.verification_workspace is not None,
                    "parent_coordinates": diff_coords["parent_coordinates"],
                    "changed_files_summary": diff_coords["changed_files_summary"],
                    "changed_file_coordinates": diff_coords["changed_file_coordinates"],
                    "baseline_changed_files_summary": diff_coords[
                        "baseline_changed_files_summary"
                    ],
                    "baseline_changed_file_coordinates": diff_coords[
                        "baseline_changed_file_coordinates"
                    ],
                    "execution_mode": eff_exec_mode,
                    "warm_hygiene_summary": warm_hygiene_summary,
                    "artifacts_dir": artifacts_dir,
                    "artifacts_inventory": artifacts_inventory,
                    "artifacts_inventory_text": (
                        ", ".join(artifacts_inventory) if artifacts_inventory else "empty"
                    ),
                    "private_eval_dir": private_eval_dir,
                    "private_eval_inventory": private_eval_inventory,
                    "private_eval_inventory_text": (
                        ", ".join(private_eval_inventory) if private_eval_inventory else ""
                    ),
                    "experiment_report_json_path": report_json_path,
                    "claim_file_path": claim_file,
                    "exploration_record_path": item_dir / item.exploration_record_path,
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
            self.sync_accessible_directories()
            request = _PublicationReviewRequest(
                specs={s.exploration_id: s for s in specs},
                conclusion_validator=validate_conclusion_fn,
            )
            self._active_publication_request = request
            prior_bound = self.temporary_bound_node_ids
            self.temporary_bound_node_ids = tuple(
                s.exploration_id for s in specs if s.exploration_id != BASELINE_ID
            )
            self.workflow.begin_active_review()
            try:
                verification_ws_map = {
                    s.exploration_id: s.verification_workspace
                    for s in specs
                    if s.verification_workspace is not None
                }
                precomputed_header = await asyncio.to_thread(
                    build_checker_header,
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
                await self.workflow.commit_consumed_steering_feedback(
                    steering_feedback,
                    checker=self,
                )
                return request.verdict
            finally:
                self.workflow.end_active_review()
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
            self.sync_accessible_directories()
            request = _ReferenceReviewRequest()
            self._active_reference_request = request
            self.workflow.begin_active_review()
            try:
                claims_dir = self.workflow.workflow_runtime_directory / "author_claims"
                claims_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                safe_agent = (
                    "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in self.agent_name)
                    or "checker"
                )
                claim_file = (claims_dir / f"reference-adoption-{safe_agent}.md").resolve()
                write_private_text(
                    claim_file,
                    (
                        "# Untrusted `--reference` Frontier Adoption Plan to Falsify\n\n"
                        "Inspect the primary `--reference` checkouts, raw `artifacts/`, and task "
                        "constraints on disk first before reading this proposed adoption summary.\n\n"
                        f"{plan_summary.strip() or '(none supplied)'}\n"
                    ),
                )
                intent_path = operator_intent_file_path(target_dir)
                standards = ", ".join(
                    f"`{p}`" for p in resolve_principle_paths(("eval", "code_review", "oversight"))
                )
                telemetry_hdr = await asyncio.to_thread(build_checker_header, target_dir)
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
                        "claim_file_path": claim_file,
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
                await self.workflow.commit_consumed_steering_feedback(
                    steering_feedback,
                    checker=self,
                )
                return request.decision
            finally:
                self.workflow.end_active_review()
                if self._active_reference_request is request:
                    self._active_reference_request = None

    async def verify_knowledge_turn(self, spec: KnowledgeReviewSpec) -> KnowledgeCheckVerdict:
        """Run a fresh zero-context blind check on a staged `knowledge-1` add/edit/merge/delete turn."""
        async with self._review_lock:
            if spec.target_session_dir is not None:
                target_dir = spec.target_session_dir.expanduser().resolve()
            else:
                parent = self.workflow.attached_parent
                if parent is not None and callable(
                    parent_target_fn := getattr(parent, "resolve_target_session_dir", None)
                ):
                    target_dir = Path(parent_target_fn()).expanduser().resolve()
                else:
                    target_dir = self.workflow.resolve_target_session_dir()
            local_intent_path, steering_feedback = await self.workflow.acquire_steering_context(
                self,
                target_dir,
            )
            await self._prepare_fresh_blind_conversation()
            request = _KnowledgeReviewRequest(spec=spec)
            self._active_knowledge_request = request
            resolved_probe_py = resolve_knowledge_probe_python(
                task_env=spec.task_env,
                working_directory=spec.working_directory,
            )
            request.resolved_probe_python = resolved_probe_py
            published_dir = (
                spec.published_target_knowledge_dir.expanduser().resolve()
                if spec.published_target_knowledge_dir is not None
                else spec.target_knowledge_dir.expanduser().resolve()
            )
            effective_visibility: Literal["public", "private", "session"] = (
                resolve_knowledge_tree_visibility(published_dir)
                if spec.visibility == "auto"
                else spec.visibility
            )
            request.effective_visibility = effective_visibility
            touched_cards = _extract_touched_card_paths(spec.turn_diff)
            request.touched_cards = touched_cards
            previous_env_vars = dict(self.agent_runtime.agent_config.environment_variables)
            probe_shell_env = build_probe_shell_environment(
                probe_python=resolved_probe_py,
                task_env=spec.task_env,
                working_directory=spec.working_directory,
            )
            if self.agent_runtime.agent_config.environment_variables != probe_shell_env:
                self.agent_runtime.agent_config.environment_variables = probe_shell_env
                if not self.agent_runtime.dormant and not self.agent_runtime.closed:
                    self.agent_runtime.config_restart_pending = True
            self.refresh_system_prompt()
            self.sync_accessible_directories()
            self.workflow.begin_active_review()
            try:
                claims_dir = self.workflow.workflow_runtime_directory / "author_claims"
                claims_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                safe_agent = (
                    "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in self.agent_name)
                    or "checker"
                )
                claim_file = (claims_dir / f"knowledge-{spec.mode}-{safe_agent}-claim.md").resolve()
                write_private_text(
                    claim_file,
                    (
                        f"# Untrusted Knowledge Turn Summary (`{spec.mode}`)\n\n"
                        "Verify every modified or deleted card directly against raw `artifacts/`, "
                        "workspace diffs, or primary cached papers/repositories before reading this summary.\n\n"
                        f"{spec.author_summary.strip() or '(none supplied)'}\n"
                    ),
                )
                diff_file = (claims_dir / f"knowledge-{spec.mode}-{safe_agent}-turn.diff").resolve()
                write_private_text(diff_file, (spec.turn_diff.unified_diff or "").rstrip() + "\n")
                standards = ", ".join(
                    f"`{p}`"
                    for p in resolve_principle_paths(
                        ("code_review", "ui_copy", "code_style", "eval")
                    )
                )
                touched_files = await asyncio.to_thread(
                    _collect_touched_knowledge_files,
                    spec.target_knowledge_dir,
                    (*spec.turn_diff.added, *spec.turn_diff.modified),
                    overlay_knowledge_dir=spec.overlay_knowledge_dir,
                )
                active_overlay_dir = (
                    spec.overlay_knowledge_dir.resolve()
                    if (
                        spec.overlay_knowledge_dir is not None
                        and spec.overlay_knowledge_dir.is_dir()
                    )
                    else None
                )
                changed_rels = (*spec.turn_diff.added, *spec.turn_diff.modified)
                executed_probes: tuple[str, ...] = ()
                probe_precheck_error = ""
                verified_digest = ""
                has_tree_mutations = bool(changed_rels or spec.turn_diff.removed)
                if spec.target_knowledge_dir.is_dir() and has_tree_mutations:
                    current_files = await asyncio.to_thread(
                        snapshot_knowledge_files,
                        spec.target_knowledge_dir,
                        overlay_root=active_overlay_dir,
                    )
                    live_digest = compute_knowledge_tree_digest(
                        current_files,
                        changed_rel_paths=changed_rels,
                        probe_python=resolved_probe_py,
                    )
                    if spec.verified_tree_digest and spec.verified_tree_digest == live_digest:
                        executed_probes = spec.verified_executed_probes
                        verified_digest = live_digest
                    else:
                        try:
                            _, executed_probes = await asyncio.to_thread(
                                verify_knowledge_turn_precheck,
                                spec.target_knowledge_dir,
                                overlay_root=active_overlay_dir,
                                visibility=effective_visibility,
                                changed_rel_paths=changed_rels,
                                probe_python=resolved_probe_py,
                                task_env=spec.task_env,
                                working_directory=spec.working_directory,
                            )
                            post_files = await asyncio.to_thread(
                                snapshot_knowledge_files,
                                spec.target_knowledge_dir,
                                overlay_root=active_overlay_dir,
                            )
                            verified_digest = compute_knowledge_tree_digest(
                                post_files,
                                changed_rel_paths=changed_rels,
                                probe_python=resolved_probe_py,
                            )
                        except ValueError as precheck_err:
                            probe_precheck_error = str(precheck_err)
                request.probe_precheck_error = probe_precheck_error
                request.executed_companion_probes = executed_probes
                request.verified_tree_digest = verified_digest
                prompt = self.workflow.render_role_prompt(
                    "checker/verify_knowledge.j2",
                    {
                        "mode": spec.mode,
                        "target_session_directory": target_dir,
                        "target_knowledge_dir": spec.target_knowledge_dir.resolve(),
                        "published_target_knowledge_dir": published_dir,
                        "overlay_knowledge_dir": active_overlay_dir,
                        "probe_python_path": resolved_probe_py,
                        "operator_intent_path": operator_intent_file_path(target_dir),
                        "local_operator_intent_path": local_intent_path,
                        "steering_feedback": steering_feedback,
                        "standards_text": standards,
                        "added_paths": list(spec.turn_diff.added),
                        "modified_paths": list(spec.turn_diff.modified),
                        "deleted_paths": list(spec.turn_diff.removed),
                        "touched_cards": list(touched_cards),
                        "touched_files": touched_files,
                        "executed_companion_probes": list(executed_probes),
                        "probe_precheck_error": probe_precheck_error,
                        "diff_file_path": diff_file,
                        "dossier_path": spec.dossier_path,
                        "evidence_paths": [p.resolve() for p in spec.evidence_paths if p.exists()],
                        "claim_file_path": claim_file,
                        "tool": "submit_knowledge_check",
                    },
                )
                ok = await self.request_submission(
                    prompt,
                    self.knowledge_tools,
                    retry_prompt=(
                        "Your visible blind-review analysis is already in context: call "
                        "`submit_knowledge_check` directly now without repeating your prose."
                    ),
                )
                if not ok or request.verdict is None:
                    raise AgentStepSubmissionError(
                        f"{self.get_full_name()} did not call `submit_knowledge_check`.",
                        agent=self,
                        step=self.knowledge_tools.step,
                    )
                await self.workflow.commit_consumed_steering_feedback(
                    steering_feedback,
                    checker=self,
                )
                return request.verdict
            finally:
                self.workflow.end_active_review()
                if self.agent_runtime.agent_config.environment_variables != previous_env_vars:
                    self.agent_runtime.agent_config.environment_variables = previous_env_vars
                    if not self.agent_runtime.dormant and not self.agent_runtime.closed:
                        self.agent_runtime.config_restart_pending = True
                if self._active_knowledge_request is request:
                    self._active_knowledge_request = None
                await asyncio.to_thread(
                    cleanup_knowledge_bytecode_artifacts,
                    spec.target_knowledge_dir,
                )
                if spec.overlay_knowledge_dir is not None and spec.overlay_knowledge_dir.is_dir():
                    await asyncio.to_thread(
                        cleanup_knowledge_bytecode_artifacts,
                        spec.overlay_knowledge_dir,
                    )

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

    async def submit_knowledge_check(
        self,
        *,
        approved: bool,
        inspected_primary_paths: list[str],
        independent_reconstruction: str,
        reason: str,
        approved_cards: list[str] | None = None,
        rejected_cards: list[str] | None = None,
    ) -> dict[str, object]:
        """Submit the blind verification decision (whole-batch or per-card) for a staged `knowledge-1` turn."""
        self.require_tool_submission("submit_knowledge_check")
        active_req = self._active_knowledge_request
        if active_req is None:
            raise ToolError("No active knowledge verification turn is bound on this Checker.")
        try:
            verdict = KnowledgeCheckVerdict(
                approved=approved,
                approved_cards=list(approved_cards or ()),
                rejected_cards=list(rejected_cards or ()),
                inspected_primary_paths=inspected_primary_paths,
                independent_reconstruction=independent_reconstruction,
                reason=reason,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error
        spec = active_req.spec
        kb_target_dir = spec.target_session_dir or self.workflow.resolve_target_session_dir()
        for raw_path in verdict.inspected_primary_paths:
            if (
                resolve_inspected_primary_path(
                    raw_path,
                    session_dirs=(kb_target_dir, self.workflow.resolve_target_session_dir()),
                )
                is None
            ):
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )
        touched_set = set(active_req.touched_cards)
        norm_approved = _normalize_verdict_card_list(
            verdict.approved_cards,
            touched_cards=touched_set,
            staging_dir=spec.target_knowledge_dir,
            published_dir=spec.published_target_knowledge_dir,
            field_name="approved_cards",
        )
        norm_rejected = _normalize_verdict_card_list(
            verdict.rejected_cards,
            touched_cards=touched_set,
            staging_dir=spec.target_knowledge_dir,
            published_dir=spec.published_target_knowledge_dir,
            field_name="rejected_cards",
        )
        overlap = sorted(set(norm_approved) & set(norm_rejected))
        if overlap:
            raise ToolError(
                f"Card(s) {overlap!r} cannot appear in both `approved_cards` and `rejected_cards`."
            )
        if verdict.approved and norm_rejected:
            raise ToolError(
                "Pass `approved=False` alongside `approved_cards` and `rejected_cards` when "
                "approving only a subset of cards in a batch."
            )
        if verdict.approved and norm_approved and touched_set and set(norm_approved) != touched_set:
            missing = sorted(touched_set - set(norm_approved))
            raise ToolError(
                f"Cannot pass `approved=True` with only a subset in `approved_cards` "
                f"(omitted: {missing!r}). For partial-batch sign-off, pass `approved=False` "
                "with explicit `approved_cards` and `rejected_cards`; to approve the whole "
                "batch, leave `approved_cards` empty or list every touched card."
            )
        if verdict.approved and not norm_approved and active_req.touched_cards:
            norm_approved = list(active_req.touched_cards)
        elif not verdict.approved and norm_approved:
            if not norm_rejected:
                norm_rejected = [c for c in active_req.touched_cards if c not in set(norm_approved)]
            if not norm_rejected and touched_set and set(norm_approved) == touched_set:
                raise ToolError(
                    "All touched cards are listed in `approved_cards`; pass `approved=True` instead."
                )
        verdict = verdict.model_copy(
            update={"approved_cards": norm_approved, "rejected_cards": norm_rejected}
        )

        if verdict.approved or verdict.approved_cards:
            if verdict.approved and active_req.probe_precheck_error:
                raise ToolError(
                    "Cannot approve knowledge turn while deterministic `<15s` probe or tree "
                    f"verification failed: {active_req.probe_precheck_error}"
                )
            changed_rels = (*spec.turn_diff.added, *spec.turn_diff.modified)
            has_tree_mutations = bool(changed_rels or spec.turn_diff.removed)
            if spec.target_knowledge_dir.is_dir() and has_tree_mutations:
                active_overlay_dir = (
                    spec.overlay_knowledge_dir.resolve()
                    if (
                        spec.overlay_knowledge_dir is not None
                        and spec.overlay_knowledge_dir.is_dir()
                    )
                    else None
                )
                probe_py = active_req.resolved_probe_python or resolve_knowledge_probe_python(
                    task_env=spec.task_env,
                    working_directory=spec.working_directory,
                )
                current_files = await asyncio.to_thread(
                    snapshot_knowledge_files,
                    spec.target_knowledge_dir,
                    overlay_root=active_overlay_dir,
                )
                current_digest = compute_knowledge_tree_digest(
                    current_files,
                    changed_rel_paths=changed_rels,
                    probe_python=probe_py,
                )
                whole_tree_verified = bool(
                    not active_req.probe_precheck_error
                    and active_req.verified_tree_digest
                    and active_req.verified_tree_digest == current_digest
                )
                if not whole_tree_verified:
                    if verdict.approved:
                        try:
                            await asyncio.to_thread(
                                verify_knowledge_turn_precheck,
                                spec.target_knowledge_dir,
                                overlay_root=active_overlay_dir,
                                visibility=active_req.effective_visibility,
                                changed_rel_paths=changed_rels,
                                probe_python=probe_py,
                                task_env=spec.task_env,
                                working_directory=spec.working_directory,
                            )
                            post_files = await asyncio.to_thread(
                                snapshot_knowledge_files,
                                spec.target_knowledge_dir,
                                overlay_root=active_overlay_dir,
                            )
                            active_req.verified_tree_digest = compute_knowledge_tree_digest(
                                post_files,
                                changed_rel_paths=changed_rels,
                                probe_python=probe_py,
                            )
                        except ValueError as precheck_err:
                            raise ToolError(
                                "Cannot approve knowledge turn: `<15s` companion probe or tree "
                                f"check failed ({precheck_err})."
                            ) from precheck_err
                    else:
                        resolved_staging = spec.target_knowledge_dir.expanduser().resolve()
                        resolved_published = (
                            spec.published_target_knowledge_dir.expanduser().resolve()
                            if spec.published_target_knowledge_dir is not None
                            else None
                        )
                        resolved_pub_overlay = (
                            spec.published_overlay_knowledge_dir.expanduser().resolve()
                            if (
                                spec.published_overlay_knowledge_dir is not None
                                and spec.published_overlay_knowledge_dir.is_dir()
                            )
                            else None
                        )
                        if (
                            resolved_published is not None
                            and resolved_published != resolved_staging
                            and resolved_published.is_dir()
                        ):
                            subset_before_files = await asyncio.to_thread(
                                snapshot_knowledge_files,
                                resolved_published,
                                overlay_root=resolved_pub_overlay,
                            )
                        else:
                            subset_before_files = {
                                rel: payload
                                for rel, payload in current_files.items()
                                if rel != INDEX_FILENAME
                                and card_key_for_knowledge_rel(rel) not in touched_set
                            }
                        work_parent = self.workflow.session_directory / "runtime"

                        def _run_subset_precheck(
                            before_snap: Mapping[str, bytes] = subset_before_files,
                            after_snap: Mapping[str, bytes] = current_files,
                            approved_list: Sequence[str] = verdict.approved_cards,
                            parent_dir: Path = work_parent,
                            eff_vis: Literal[
                                "public", "private", "session"
                            ] = active_req.effective_visibility,
                            py_bin: str = probe_py,
                            env_map: Mapping[str, str] | None = spec.task_env,
                            work_dir: Path | None = spec.working_directory,
                        ) -> None:
                            with verified_approved_card_subset_tree(
                                before_files=before_snap,
                                after_files=after_snap,
                                approved_cards=approved_list,
                                work_parent_dir=parent_dir,
                                visibility=eff_vis,
                                probe_python=py_bin,
                                task_env=env_map,
                                working_directory=work_dir,
                                dir_prefix=".partial-precheck-",
                            ):
                                pass

                        try:
                            await asyncio.to_thread(_run_subset_precheck)
                        except ValueError as precheck_err:
                            raise ToolError(
                                f"Cannot approve `approved_cards` {verdict.approved_cards!r}: "
                                f"`<15s` companion probe or tree check failed ({precheck_err})."
                            ) from precheck_err
        active_req.verdict = verdict
        if spec.on_verdict_submitted is not None:
            await asyncio.to_thread(spec.on_verdict_submitted, verdict)
        return {
            "recorded": True,
            "approved": verdict.approved,
            "approved_cards": list(verdict.approved_cards),
            "rejected_cards": list(verdict.rejected_cards),
        }

    def _target_requires_warm_state_hygiene(self, target_dir: Path) -> bool:
        """Resolve whether `target_dir`'s active contract or workflow requires `warm_state_hygiene`."""
        parent = self.workflow.attached_parent
        if parent is not None:
            parent_fn = getattr(parent, "requires_warm_state_hygiene", None)
            if callable(parent_fn):
                return bool(parent_fn())
        runtime_dir = target_dir / WorkflowConfig.RUNTIME_DIR_NAME
        ckpt_path = runtime_dir / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME / "checkpoint.json"
        if ckpt_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                raw_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
                det = raw_ckpt.get("deterministic_scheduler") if isinstance(raw_ckpt, dict) else None
                contract = det.get("contract") if isinstance(det, dict) else None
                explicit = (
                    contract.get("requires_warm_state_hygiene")
                    if isinstance(contract, dict)
                    else None
                )
                if isinstance(explicit, bool):
                    return explicit
        session_path = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
        if session_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                raw_sess = json.loads(session_path.read_text(encoding="utf-8"))
                wf_spec = (
                    str(raw_sess.get("workflow_spec") or "").strip().replace("\\", "/").lower()
                    if isinstance(raw_sess, dict)
                    else ""
                )
                if wf_spec == "task-inference" or wf_spec.endswith(
                    ("/task-inference", "/task/inference")
                ):
                    return True
        return False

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
                if (
                    resolve_inspected_primary_path(
                        raw_path,
                        session_dirs=(target_dir,),
                    )
                    is None
                ):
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
            cand_item: ExplorationItem | None = None
            if verdict.approved and not spec.is_baseline:
                cand_item = pool.get(cid)
                cand_dir = pool.item_directory(cid, cand_item.name)
                rep_file = cand_dir / EXPERIMENT_REPORT_FILENAME
                rep_sub: ExperimentReportSubmission | None = None
                if rep_file.is_file():
                    try:
                        rep_sub = ExperimentReportSubmission.model_validate_json(
                            rep_file.read_text(encoding="utf-8")
                        )
                    except (OSError, ValueError) as rep_err:
                        raise ToolError(
                            f"Cannot approve `#{cid}`: `{rep_file}` failed validation ({rep_err})."
                        ) from rep_err
                eff_exec_mode = (
                    rep_sub.execution_mode
                    if (rep_sub is not None and rep_sub.execution_mode is not None)
                    else cand_item.execution_mode
                )
                has_comparable = any(
                    m.status in ("valid", "reference") and m.value is not None
                    for m in cand_item.measurements
                )
                has_failed = any(m.status == "failed" for m in cand_item.measurements)
                if eff_exec_mode in ("warm_reuse", "hot_reload") and has_comparable:
                    if rep_sub is not None and rep_sub.warm_state_hygiene is not None:
                        local_roots = [cand_dir, target_dir]
                        if (
                            cand_item.code_workspace_path
                            and Path(cand_item.code_workspace_path).is_dir()
                        ):
                            local_roots.append(Path(cand_item.code_workspace_path).resolve())
                        try:
                            validate_local_evidence(
                                rep_sub.warm_state_hygiene.evidence,
                                local_roots=tuple(local_roots),
                                relative_base=cand_dir,
                            )
                        except ValueError as ev_err:
                            raise ToolError(
                                f"Cannot approve `{eff_exec_mode}` candidate `#{cid}`: "
                                f"`warm_state_hygiene.evidence` is invalid ({ev_err})."
                            ) from ev_err
                        if verdict.warm_state_hygiene_verified is not True:
                            raise ToolError(
                                f"Candidate `#{cid}` was measured via `{eff_exec_mode}`; inspect "
                                f"`warm_state_hygiene` in `{rep_file}` and `{rep_sub.warm_state_hygiene.evidence}` "
                                "directly, then pass `warm_state_hygiene_verified=True` on approval "
                                "(or reject if resident state leaked or workload volume drifted)."
                            )
                    elif not has_failed and self._target_requires_warm_state_hygiene(target_dir):
                        raise ToolError(
                            f"Cannot approve `{eff_exec_mode}` candidate `#{cid}`: the active "
                            "stateful `evaluation_contract` or workflow requires a structured "
                            "`warm_state_hygiene` receipt in `experiment_report.json` proving "
                            "resident state flush and workload conservation."
                        )
            if verdict.approved and active_req.conclusion_validator is not None:
                item = cand_item or pool.get(cid)
                try:
                    active_req.conclusion_validator(item, spec.publish, verdict.reason)
                except ValueError as error:
                    raise ToolError(str(error)) from error
            normalized_verdicts.append(
                verdict.model_copy(
                    update={
                        "exploration_item_id": cid,
                        "rejection_kind": effective_kind,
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
    agent_name: str = "checker",
) -> Path:
    """Persist untrusted author claim headline and post-run causal notes to disk outside Turn 1."""
    safe_agent = (
        "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in agent_name) or "checker"
    )
    safe_id = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in spec.exploration_id)
    claim_path = (claims_dir / f"candidate-{safe_agent}-{safe_id or 'item'}.md").resolve()
    sections = [
        f"# Untrusted Author Submission to Falsify: Candidate `#{spec.exploration_id}` (`{item.name}`)",
        "",
        "Treat every statement below as an author hypothesis to test against complete source modules, "
        "raw `artifacts/`, and independent probe/holdout runs.",
        "",
        "## Author Claim Headline",
        spec.author_claim_headline.strip() or "(none supplied)",
    ]
    if item.causal_notes.strip():
        sections.extend(
            [
                "",
                "## Author Post-Run Causal Notes",
                item.causal_notes.strip(),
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


def _extract_path_candidates_from_mapping(payload: dict[str, object]) -> list[str]:
    """Extract plausible file-path strings from a tool-call input dictionary."""
    found: list[str] = []
    for key in (
        "path",
        "Path",
        "file_path",
        "filePath",
        "filename",
        "target_file",
        "TargetFile",
        "AbsolutePath",
        "directory",
        "DirectoryPath",
    ):
        raw = payload.get(key)
        if isinstance(raw, str) and (cleaned := raw.strip()):
            found.append(cleaned)
    return found


def extract_inspected_file_clues(
    transcript_paths: Sequence[Path],
    *,
    limit: int = _MAX_TIMEOUT_FILE_CLUES,
) -> tuple[str, ...]:
    """Scan active Checker JSONL transcripts for read/inspect file path clues without raising on bad lines."""
    clues: list[str] = []
    seen: set[str] = set()

    def _record_clue(raw: str) -> None:
        cleaned = raw.strip()
        if cleaned and cleaned not in seen and len(clues) < limit:
            seen.add(cleaned)
            clues.append(cleaned)

    def _inspect_tool_call(name: str, args: object) -> None:
        low_name = name.strip().lower().rsplit(".", 1)[-1].rsplit(":", 1)[-1]
        if low_name not in READ_TOOL_TOKENS:
            return
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return
        if isinstance(args, dict):
            for candidate in _extract_path_candidates_from_mapping(args):
                _record_clue(candidate)

    for tx_path in transcript_paths:
        if len(clues) >= limit:
            break
        try:
            text = tx_path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            logger.warning("Could not read Checker transcript {} for timeout clues: {}", tx_path, error)
            continue
        for raw_line in text.splitlines():
            if len(clues) >= limit:
                break
            stripped = raw_line.strip()
            if not stripped.startswith("{"):
                continue
            try:
                entry = json.loads(stripped)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            # Handle Codex function_call / tool_call top-level entries.
            if entry.get("type") in {"function_call", "tool_call"} and isinstance(
                entry.get("name"), str
            ):
                _inspect_tool_call(entry["name"], entry.get("arguments") or entry.get("input"))
            # Handle Antigravity TOOL_CALL / step_update entries.
            for tool_obj_key in ("toolCall", "tool_info", "payload"):
                tool_obj = entry.get(tool_obj_key)
                if isinstance(tool_obj, dict) and isinstance(tool_obj.get("name"), str):
                    _inspect_tool_call(
                        tool_obj["name"],
                        tool_obj.get("parameters")
                        or tool_obj.get("arguments")
                        or tool_obj.get("input"),
                    )
            # Handle Claude / Pi assistant message content blocks.
            msg = entry.get("message")
            blocks = msg.get("content") if isinstance(msg, dict) else entry.get("content")
            if isinstance(blocks, list):
                for block in blocks:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") in {"tool_use", "toolCall", "function_call"} and isinstance(
                        block.get("name"), str
                    ):
                        _inspect_tool_call(
                            block["name"],
                            block.get("input") or block.get("arguments"),
                        )
    return tuple(clues)


def _extract_touched_card_paths(turn_diff: KnowledgeTurnDiff) -> tuple[str, ...]:
    """Return sorted `<category>/<slug>.md` card paths owning every added, modified, or removed file."""
    cards: set[str] = set()
    for raw_rel in (*turn_diff.added, *turn_diff.modified, *turn_diff.removed):
        if card_key := card_key_for_knowledge_rel(raw_rel):
            cards.add(card_key)
    return tuple(sorted(cards))


def _normalize_verdict_card_list(
    raw_cards: Sequence[str],
    *,
    touched_cards: set[str],
    staging_dir: Path,
    published_dir: Path | None,
    field_name: str,
) -> list[str]:
    """Normalize and validate Checker `approved_cards` / `rejected_cards` against `touched_cards`."""
    resolved_staging = staging_dir.expanduser().resolve()
    resolved_published = published_dir.expanduser().resolve() if published_dir is not None else None
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in raw_cards:
        cleaned = raw.strip().strip("`'\"").replace("\\", "/")
        if not cleaned:
            continue
        cand_path = safe_expanduser(cleaned)
        rel_str = cleaned
        if cand_path is not None and cand_path.is_absolute():
            resolved_cand = cand_path.resolve(strict=False)
            if resolved_cand.is_relative_to(resolved_staging):
                rel_str = resolved_cand.relative_to(resolved_staging).as_posix()
            elif resolved_published is not None and resolved_cand.is_relative_to(resolved_published):
                rel_str = resolved_cand.relative_to(resolved_published).as_posix()
        rel_str = rel_str.removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX).lstrip("./")
        if rel_str.startswith("knowledge/"):
            rel_str = rel_str.removeprefix("knowledge/")
        parts = rel_str.split("/")
        if len(parts) >= 3 or (len(parts) == 2 and not parts[1].endswith(".md")):
            rel_str = f"{parts[0]}/{parts[1]}.md"
        if touched_cards and rel_str not in touched_cards:
            raise ToolError(
                f"`{field_name}` entry `{raw}` (`{rel_str}`) does not match any touched card "
                f"in this turn ({sorted(touched_cards)!r})."
            )
        if rel_str not in seen:
            seen.add(rel_str)
            normalized.append(rel_str)
    return normalized


def _append_companion_tree_files(
    companion_dir: Path,
    touched_map: dict[Path, None],
) -> None:
    if not companion_dir.is_dir() or companion_dir.is_symlink():
        return
    for asset in sorted(companion_dir.rglob("*")):
        rel_parts = asset.relative_to(companion_dir).parts
        if any(
            part in IGNORED_KNOWLEDGE_ASSET_NAMES or part.endswith(".pyc") for part in rel_parts
        ):
            continue
        if asset.is_file() and not asset.is_symlink():
            touched_map[asset.resolve()] = None


def _collect_touched_knowledge_files(
    target_knowledge_dir: Path,
    relative_paths: Sequence[str],
    *,
    overlay_knowledge_dir: Path | None = None,
) -> list[Path]:
    """Resolve touched knowledge articles plus companion files across `<slug>/` and `local/` overlay."""
    resolved_kb_dir = target_knowledge_dir.resolve()
    resolved_overlay_dir = (
        overlay_knowledge_dir.resolve(strict=False) if overlay_knowledge_dir is not None else None
    )
    touched_map: dict[Path, None] = {}
    for rel in relative_paths:
        if rel.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX):
            if resolved_overlay_dir is None:
                continue
            ov_rel = rel.removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX)
            ov_candidate = (resolved_overlay_dir / ov_rel).resolve()
            if ov_candidate.is_file() and not ov_candidate.is_symlink():
                touched_map[ov_candidate] = None
            ov_parts = Path(ov_rel).parts
            if len(ov_parts) >= 2:
                paired_card = (resolved_kb_dir / ov_parts[0] / f"{ov_parts[1]}.md").resolve()
                if paired_card.is_file() and not paired_card.is_symlink():
                    touched_map[paired_card] = None
            continue

        candidate = (resolved_kb_dir / rel).resolve()
        if not candidate.is_file() or candidate.is_symlink():
            continue
        touched_map[candidate] = None
        if candidate.suffix == ".md" and candidate.parent != resolved_kb_dir:
            _append_companion_tree_files(candidate.with_suffix(""), touched_map)
            if resolved_overlay_dir is not None:
                rel_stem = candidate.relative_to(resolved_kb_dir).with_suffix("")
                _append_companion_tree_files(resolved_overlay_dir / rel_stem, touched_map)
    return list(touched_map)
