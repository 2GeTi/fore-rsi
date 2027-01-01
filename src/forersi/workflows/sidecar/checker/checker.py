# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Fresh-context cross-family blind `CheckerAgent`, Screen-1 inversion prompts, and 4-field verdicts."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage.saved_transcript import (
    count_member_tool_breakdown,
    iter_transcript_tool_calls,
    list_saved_member_transcript_files,
)
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import AGENT_ACCESSIBLE_DIR_MODE, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.utils.prompt_renderer import format_human_list
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.coordinator_agent import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    collect_workspace_code_footprint,
)
from forersi.workflow_runtimes.handoffs.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    READ_TOOL_TOKENS,
    capture_session_snapshot,
    format_session_snapshot,
)
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.change_summary import (
    WORKSPACE_PATCH_FILENAME,
    collect_candidate_diff_coordinates,
    collect_git_ref_file_deltas,
    collect_workspace_tree_file_deltas,
    resolve_clean_parent_git_commit,
    summarize_artifacts_inventory,
)
from forersi.workflow_runtimes.workspaces.patches import read_archived_patch_metadata
from forersi.workflow_runtimes.workspaces.provisioning import (
    FINGERPRINT_IGNORED_SUFFIXES,
    FINGERPRINT_SKIPPED_DIRS,
    compute_workspace_fingerprint,
    is_populated_checkout_directory,
    list_non_ignored_workspace_files,
    provision_workspace_checkout_readonly,
    remove_provisioned_workspace,
    same_directory,
)

if TYPE_CHECKING:
    from .workflow import SidecarCheckerWorkflow

type CheckerNextStep = Literal["select_direction", "work", "study", "reflect"]
type CheckerOutcome = Literal["mature", "reference", "retire", "revise"]
type ConclusionValidator = Callable[[ExplorationItem, CheckerOutcome, str], None]

__all__ = [
    "CHECKER_SOFT_WRAPUP_RATIO",
    "REVIEW_HISTORY_DIR_NAME",
    "TIMEOUT_DIAGNOSTICS_DIR_NAME",
    "UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS",
    "CheckerAgent",
    "CheckerNextStep",
    "CheckerOutcome",
    "ConclusionValidator",
    "CoordinatorAgent",
    "PublicationCandidateSpec",
    "PublicationCheck",
    "PublicationVerdict",
    "TaskStopConfirmation",
    "extract_inspected_file_clues",
    "find_persisted_checker_verdict",
    "is_verified_zero_code_diff_candidate",
    "load_prior_checker_verdicts",
    "persist_checker_verdict",
    "provision_verification_workspace",
]

UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS = 1800.0
CHECKER_SOFT_WRAPUP_RATIO = 0.75
TIMEOUT_DIAGNOSTICS_DIR_NAME = "timeout_diagnostics"
REVIEW_HISTORY_DIR_NAME = "review_history"
_MAX_TIMEOUT_FILE_CLUES = 64
_VERDICT_APPEND_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class PublicationCandidateSpec:
    """Immutable inputs describing one candidate submitted for blind `Checker` review."""

    exploration_id: str
    is_baseline: bool = False
    author_claim_headline: str = ""
    verification_workspace: Path | None = None
    previous_checker_feedback: tuple[str, ...] = ()
    submission_token: str = ""
    is_zero_code_diff: bool = False


class PublicationVerdict(BaseModel):
    """Four-field blind verification verdict for one candidate in `submit_publication_check`."""

    model_config = ConfigDict(extra="forbid")

    exploration_item_id: RequiredText
    next_step: CheckerNextStep = Field(
        description=(
            "Where the Explorer routes next: `'select_direction'` (settled cleanly -> pick a new "
            "branch), `'reflect'` (pause 1 lock-free turn to digest expectation misses, disproved "
            "assumptions, or repeated pitfalls before acting next), `'work'` (revise code/fix bug, "
            "strip failed code to salvage a verified asset, or push this branch instead of giving "
            "up), or `'study'` (deepen primary study first)."
        ),
    )
    outcome: CheckerOutcome = Field(
        description=(
            "4-tier settlement or revision outcome: `'mature'` (verified trunk win, #0 baseline, "
            "parity-checked trunk cleanup/refactor, or trunk-ready speedup/foundation), "
            "`'reference'` (preserved settled reference anchor with workspace intact: verified "
            "constructive reusable kernel/verifier/profiler, `fix bug` repair, clean orthogonal "
            "sub-module win, or runnable Gen-1 paradigm foundation — never pure negative-result "
            "disproof shells), `'retire'` (confirmed failed/broken/dead-end, cosmetic churn, or "
            "disproof-only branch whose workspace is reclaimed), or `'revise'` (send back to fix "
            "defects, clean messy wins, strip noisy patches around a salvageable asset, or push "
            "further)."
        ),
    )
    feedback: RequiredText = Field(
        description=(
            "Actionable feedback persisted to disk for the Explorer and later Checker rounds. "
            "Never leak raw hidden holdout items, answers, or per-item failure logs from "
            "the isolated private holdout directory (`.private_eval/<session>/`)."
        ),
    )
    reason: RequiredText = Field(
        description=(
            "Sole official progress recap, objective conclusion, causal attribution, and "
            "expectation reconciliation for this node written into `record.md` and "
            "`exploration_map.md`: briefly summarize what the branch actually changed and how "
            "experiments progressed from firsthand on-disk evidence (full source modules, "
            "start-to-finish raw logs, per-slice/per-domain metrics, `#0` & parent deltas, and "
            "aggregate holdout consistency), state plainly whether the author's original plan "
            "expectation held up and why any discrepancy occurred, and note any reusable assets "
            "worth carrying forward. Never leak raw hidden holdout items, answers, per-item logs, "
            "or `.private_eval/` paths into `reason` (it is readable by Explorers)."
        ),
    )
    falsified_landmark_labels: list[str] = Field(
        default_factory=list,
        description=(
            "Optional external landmark label(s) from `reference_landmarks.json` that this node's "
            "verified evidence proved miscalibrated, impossible, or incomparable, so the host "
            "marks them `falsified_by_checker=true`."
        ),
    )
    recalibration_targets: list[str] = Field(
        default_factory=list,
        description=(
            "Optional ancestor node ID(s) (e.g. `['3', '7']`) whose earlier metrics appear "
            "harness-bug-inflated based on this `fix bug` verification, waking `Watchdog` "
            "immediately for recalibration."
        ),
    )

    @property
    def approved(self) -> bool:
        """Return `True` when this candidate settled into the tree (`mature` or `reference`)."""
        return self.outcome in ("mature", "reference")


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


@dataclass(slots=True)
class _PublicationReviewRequest:
    """Request-scoped immutable candidate specs and verdict sink for one `verify_publication_batch` call."""

    specs: dict[str, PublicationCandidateSpec]
    conclusion_validator: ConclusionValidator | None
    verdict: PublicationCheck | None = None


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


class CheckerAgent(BaseAgent):
    """Fresh-context cross-family blind reviewer settling candidates into `mature`, `reference`, `retire`, or `revise`."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge = False
    allows_team_messaging = False
    turn_timeout_seconds = UNATTENDED_CHECKER_TURN_TIMEOUT_SECONDS
    turn_timeout_retry_limit = 0
    turn_soft_wrapup_ratio = CHECKER_SOFT_WRAPUP_RATIO
    activity_kind = "reviewing"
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
        tools = [register_agent_tool(self.submit_publication_check)]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose candidate exploration ID(s) under blind review in the active turn."""
        active_req = self._active_publication_request
        return tuple(active_req.specs) if active_req is not None else ()

    def build_soft_timeout_wrapup_message(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
    ) -> str | None:
        """Compose a direct wrap-up notice near the hard blind-review wall-clock limit."""
        if self._active_publication_request is None and step != self.publication_tools.step:
            return None
        remaining = max(0, round(timeout_seconds - elapsed_seconds))
        elapsed_int = max(0, round(elapsed_seconds))
        timeout_int = max(1, round(timeout_seconds))
        ids = (
            sorted(self._active_publication_request.specs)
            if self._active_publication_request
            else []
        )
        target_clause = f" for {', '.join(f'#{cid}' for cid in ids)}" if ids else ""
        return (
            f"You have ~{remaining}s left ({elapsed_int}s/{timeout_int}s used): "
            f"wrap up new reads{target_clause} and converge on the primary code and raw "
            f"artifacts you already verified. If a critical check did not finish, state that gap "
            f"honestly with outcome='revise' and call submit_publication_check now."
        )

    def record_turn_timeout_diagnostic(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
        soft_wrapup_sent: bool,
    ) -> Path | None:
        """Persist a structured JSON diagnostic when a blind Checker turn hits hard timeout."""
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
            logger.warning("Could not count tool breakdown for {}: {}", self.get_full_name(), error)

        inspected_clues = extract_inspected_file_clues(transcript_paths)
        target_summary: dict[str, object] = {
            "target_session_directory": str(self.workflow.resolve_target_session_dir()),
            "candidate_ids": (
                list(self._active_publication_request.specs)
                if self._active_publication_request is not None
                else []
            ),
        }
        payload: dict[str, object] = {
            "timestamp_utc": now_utc.isoformat(),
            "checker": self.get_full_name(),
            "harness": self.agent_runtime.harness_name,
            "model": self.agent_runtime.agent_config.model,
            "step": step,
            "elapsed_seconds": round(max(0.0, float(elapsed_seconds)), 3),
            "timeout_seconds": round(max(0.0, float(timeout_seconds)), 3),
            "soft_wrapup_sent": bool(soft_wrapup_sent),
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
        stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
        diag_path = (diag_dir / f"{stamp}-{safe_agent}.json").resolve()
        latest_path = (diag_dir / "latest.json").resolve()
        serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        try:
            diag_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(diag_path, serialized)
            write_private_text(latest_path, serialized)
        except OSError as error:
            logger.warning("Failed to persist Checker timeout diagnostic: {}", error)
            return None
        return diag_path

    def on_turn_timeout_diagnostic_recorded(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
        diagnostic_path: Path | None,
    ) -> None:
        """Notify attached Watchdog once a Checker timeout diagnostic is persisted."""
        _ = timeout_seconds
        if diagnostic_path is None:
            return
        attached_parent = self.workflow.attached_parent
        notify_fn = (
            getattr(attached_parent, "request_watchdog_review", None)
            if attached_parent is not None
            else None
        )
        if callable(notify_fn):
            notify_fn(
                f"Checker {self.get_full_name()} timed out on {step} after "
                f"{round(elapsed_seconds)}s (diagnostic: {diagnostic_path}).",
                urgent=True,
            )

    async def _prepare_fresh_blind_conversation(self) -> None:
        """Archive any prior transcript and guarantee a brand-new zero-history conversation."""
        self.clear_pending_inbox()
        prior_id = str(getattr(self.agent_runtime, "conversation_id", "") or "")
        await self.reset_conversation()
        current_id = str(getattr(self.agent_runtime, "conversation_id", "") or "")
        if (prior_id and current_id == prior_id) or self.observed_call_count != 0:
            await self.reset_conversation()
        self.clear_pending_inbox()

    def build_publication_verification_prompt(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        local_operator_intent_path: Path | None = None,
        steering_feedback: str | None = None,
    ) -> str:
        """Assemble Screen-1 inverted blind-check prompt: primary files first, claims and prior rounds last."""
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
            f"Task revision file: `{rev.revision_file_path.resolve()}`"
            if rev is not None
            else "No task revision file persisted yet"
        )
        stops_txt = format_human_list(stop_conditions, empty="none declared", code=True)

        verification_ws_map = {
            s.exploration_id: s.verification_workspace
            for s in specs
            if s.verification_workspace is not None
        }
        snapshot = capture_session_snapshot(target_dir)
        snapshot_brief = format_session_snapshot(
            snapshot,
            include_spend=False,
            focus_node_ids=[s.exploration_id for s in specs],
            verification_workspaces=verification_ws_map,
        )

        claims_dir = self.workflow.workflow_runtime_directory / "author_claims"
        claims_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        history_dir = self.workflow.workflow_runtime_directory / REVIEW_HISTORY_DIR_NAME
        history_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        candidate_entries: list[dict[str, object]] = []
        for spec in specs:
            item = pool.get(spec.exploration_id, viewer="checker")
            item_dir = pool.item_directory(spec.exploration_id)
            checkout = (
                spec.verification_workspace
                if spec.verification_workspace is not None
                else (Path(item.code_workspace_path) if item.code_workspace_path else item_dir)
            )
            artifacts_dir = item_dir / "artifacts"
            review_kind_label = (
                "baseline #0 reality calibration"
                if spec.is_baseline
                else "blind candidate settlement (decide mature / reference / retire / revise)"
            )

            claim_file = _write_candidate_author_claim_file(
                claims_dir,
                spec=spec,
                item=item,
                agent_name=self.agent_name,
            )
            prior_file = _write_prior_checker_feedback_file(
                history_dir,
                exploration_id=spec.exploration_id,
                extra_feedback=spec.previous_checker_feedback,
            )
            diff_coords = collect_candidate_diff_coordinates(pool, item, checkout)
            structural_ledger = _build_candidate_structural_ledger(
                pool,
                item,
                item_dir,
                checkout,
                diff_coords=diff_coords,
                is_baseline=spec.is_baseline,
            )
            artifacts_inventory = summarize_artifacts_inventory(artifacts_dir)
            checker_results = item.results_for_viewer("checker")
            experiment_result_lines: list[str] = []
            for rec in checker_results:
                label_tag = f"{rec.label} | early_stopped" if rec.early_stopped else rec.label
                parts: list[str] = [f"`[{label_tag}]`"]
                if rec.metrics:
                    parts.append(
                        "metrics: " + ", ".join(f"{k}={v:g}" for k, v in rec.metrics.items())
                    )
                if rec.checks:
                    parts.append(
                        "checks: "
                        + ", ".join(
                            f"{k}={'pass' if ok else 'fail'}" for k, ok in rec.checks.items()
                        )
                    )
                if rec.elapsed_seconds is not None:
                    parts.append(f"elapsed: {rec.elapsed_seconds:.1f}s")
                if rec.summary:
                    parts.append(rec.summary)
                if rec.artifacts:
                    parts.append("artifacts: " + ", ".join(f"`{p}`" for p in rec.artifacts))
                if rec.hidden_detail_paths:
                    parts.append(
                        "private holdout details (Checker/Watchdog ONLY, never disclose items or "
                        "answers in `feedback`): "
                        + ", ".join(f"`{p}`" for p in rec.hidden_detail_paths)
                    )
                experiment_result_lines.append("; ".join(parts))
            candidate_entries.append(
                {
                    "exploration_id": spec.exploration_id,
                    "name": item.name,
                    "review_kind_label": review_kind_label,
                    "checkout_path": checkout,
                    "is_isolated_checkout": spec.verification_workspace is not None,
                    "is_zero_code_diff": bool(spec.is_zero_code_diff and not spec.is_baseline),
                    "parent_coordinates": diff_coords["parent_coordinates"],
                    "changed_files_summary": diff_coords["changed_files_summary"],
                    "changed_file_coordinates": diff_coords["changed_file_coordinates"],
                    "baseline_changed_files_summary": diff_coords["baseline_changed_files_summary"],
                    "baseline_changed_file_coordinates": diff_coords[
                        "baseline_changed_file_coordinates"
                    ],
                    "structural_ledger": structural_ledger,
                    "experiment_result_lines": experiment_result_lines,
                    "artifacts_dir": artifacts_dir,
                    "artifacts_inventory_text": (
                        ", ".join(artifacts_inventory) if artifacts_inventory else "empty"
                    ),
                    "claim_file_path": claim_file,
                    "prior_checker_feedback_path": prior_file,
                    "exploration_record_path": item_dir / item.exploration_record_path,
                }
            )

        primary_eid = specs[0].exploration_id if len(specs) == 1 else None
        all_zero_code_diff = bool(candidate_entries) and all(
            bool(entry["is_zero_code_diff"]) for entry in candidate_entries
        )
        concurrent_reviews = self.workflow.describe_other_inflight_reviews(
            exclude_ids={s.exploration_id for s in specs}
        )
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
                "snapshot_brief": snapshot_brief,
                "exploration_map_path": (
                    target_dir / "explorations" / "exploration_map.md"
                ).resolve(),
                "concurrent_reviews": concurrent_reviews,
                "eval_workers_dir": snapshot.eval_workers_dir,
                "private_eval_dir": snapshot.private_eval_dir,
                "candidate_entries": candidate_entries,
                "all_zero_code_diff": all_zero_code_diff,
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
        """Run a fresh zero-context blind check on one or more candidate submissions."""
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
            pool_for_names = self.workflow.effective_target_pool() or ExplorationPool(
                target_dir, read_only=True
            )
            inflight_entries: list[tuple[str, str, bool, str]] = []
            for spec in specs:
                node_name = ""
                with suppress(FileNotFoundError, OSError):
                    node_name = pool_for_names.get(spec.exploration_id, viewer="checker").name
                inflight_entries.append(
                    (
                        spec.exploration_id,
                        self.get_full_name(),
                        spec.is_baseline,
                        node_name,
                    )
                )
            self.workflow.register_inflight_reviews(inflight_entries)
            try:
                prompt = await asyncio.to_thread(
                    self.build_publication_verification_prompt,
                    specs,
                    local_operator_intent_path=local_intent_path,
                    steering_feedback=steering_feedback,
                )

                def _checker_retry_prompt() -> str:
                    _, non_mcp_reads = count_member_tool_breakdown(
                        self.base_workflow.session_directory,
                        self.workgroup.workgroup_name,
                        self.agent_name,
                        active_files=self.agent_runtime.conversation_files(),
                    )
                    if non_mcp_reads <= 0:
                        return (
                            "You have not inspected any raw artifacts or workspace files yet. "
                            "Do not submit a verdict before reading primary evidence firsthand: "
                            "inspect the raw artifacts and changed code now, then call "
                            "`submit_publication_check`."
                        )
                    return (
                        "Call `submit_publication_check` directly now with your verified "
                        "firsthand findings."
                    )

                ok = await self.request_submission(
                    prompt,
                    self.publication_tools,
                    retry_prompt=_checker_retry_prompt,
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
                self.workflow.unregister_inflight_reviews([s.exploration_id for s in specs])
                self.temporary_bound_node_ids = prior_bound
                if self._active_publication_request is request:
                    self._active_publication_request = None

    async def submit_publication_check(
        self,
        verdicts: list[PublicationVerdict],
        stop_confirmation: TaskStopConfirmation | None = None,
    ) -> dict[str, object]:
        """Validate, persist `feedback` to disk, and record blind verification verdicts."""
        self.require_tool_submission("submit_publication_check")
        active_req = self._active_publication_request
        if active_req is None:
            raise ToolError("No active verification batch is bound on this Checker.")
        try:
            check = PublicationCheck(verdicts=verdicts, stop_confirmation=stop_confirmation)
        except ValidationError as error:
            raise ToolError(str(error)) from error

        by_id: dict[str, PublicationVerdict] = {}
        for verdict in check.verdicts:
            normalized_id = verdict.exploration_item_id.strip().lstrip("#")
            if normalized_id in by_id:
                raise ToolError(
                    f"`verdicts` contains duplicate entry for candidate ID `#{normalized_id}`."
                )
            by_id[normalized_id] = verdict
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
            for field_name, text_val in (
                ("feedback", verdict.feedback),
                ("reason", verdict.reason),
            ):
                lowered_text = text_val.lower()
                if ".private_eval" in lowered_text or "runtime/private_eval" in lowered_text:
                    raise ToolError(
                        f"Candidate #{cid} `{field_name}` must not reference `.private_eval` or "
                        "private holdout paths (both `feedback` and `reason` are visible to Explorers)."
                    )
            if spec.is_baseline and verdict.outcome in ("reference", "retire"):
                raise ToolError(
                    "Baseline #0 cannot settle as 'reference' or 'retire'; use outcome='mature' "
                    "once verified or outcome='revise' to send it back."
                )
            if verdict.outcome in ("mature", "reference", "retire") and verdict.next_step not in (
                "select_direction",
                "reflect",
                "study",
            ):
                raise ToolError(
                    f"Candidate #{cid} has outcome={verdict.outcome!r}; route next_step to "
                    "'select_direction', 'reflect', or 'study' (use outcome='revise' to keep working on it)."
                )
            item = pool.get(cid, viewer="checker")
            if verdict.outcome == "revise":
                allowed_revise_next = (
                    ("work", "reflect", "study")
                    if item.direction_committed
                    else ("select_direction", "work", "reflect", "study")
                )
                if verdict.next_step not in allowed_revise_next:
                    raise ToolError(
                        f"Candidate #{cid} has outcome='revise'; route next_step to one of {allowed_revise_next!r}."
                    )
            if (
                verdict.outcome in ("mature", "reference")
                and active_req.conclusion_validator is not None
            ):
                try:
                    await asyncio.to_thread(
                        active_req.conclusion_validator,
                        item,
                        verdict.outcome,
                        verdict.reason,
                    )
                except ValueError as error:
                    raise ToolError(str(error)) from error
            normalized_verdicts.append(verdict.model_copy(update={"exploration_item_id": cid}))

        rev = (
            self.workflow.attached_parent.task.current_task
            if self.workflow.attached_parent is not None
            else self.workflow.task.current_task
        )
        allowed_stops = (
            list(rev.task_submission.constraints.stop_conditions) if rev is not None else []
        )
        if check.stop_confirmation is not None:
            if not any(v.outcome == "mature" for v in normalized_verdicts):
                raise ToolError(
                    "Cannot confirm `stop_confirmation` without a `mature` candidate verdict."
                )
            if allowed_stops and check.stop_confirmation.stop_condition not in allowed_stops:
                raise ToolError(
                    f"`stop_confirmation.stop_condition` must match one of {allowed_stops!r}."
                )

        # Serialize final verdict persistence cleanly across parallel Checkers.
        history_dir = self.workflow.workflow_runtime_directory / REVIEW_HISTORY_DIR_NAME
        async with self.workflow._verdict_commit_lock:
            for verdict in normalized_verdicts:
                spec_for_verdict = active_req.specs.get(verdict.exploration_item_id)
                await asyncio.to_thread(
                    persist_checker_verdict,
                    history_dir,
                    verdict,
                    checker_name=self.get_full_name(),
                    checker_model=(
                        self.agent_runtime.model_selection()[0]
                        or self.agent_runtime.agent_config.model
                        or ""
                    ),
                    submission_token=(
                        spec_for_verdict.submission_token if spec_for_verdict is not None else ""
                    ),
                    stop_confirmation=check.stop_confirmation,
                )

            active_req.verdict = PublicationCheck(
                verdicts=normalized_verdicts,
                stop_confirmation=check.stop_confirmation,
            )
        return {
            "recorded": True,
            "count": len(normalized_verdicts),
            "next": "Verdict persisted; conclude immediately in one brief sentence.",
        }


def is_verified_zero_code_diff_candidate(
    pool: ExplorationPool,
    item: ExplorationItem,
    *,
    is_baseline: bool = False,
) -> bool:
    """Return `True` when host evidence unambiguously confirms zero code diff vs any declared base snapshot.

    Never returns `True` for `#0` baseline. Falls back to `False` (full blind review) whenever
    base resolution, fingerprints, or host diffs are ambiguous.
    """
    eid = (item.exploration_id or "").strip()
    if is_baseline or eid == BASELINE_ID:
        return False

    unique_parents = tuple(
        dict.fromkeys(
            clean_pid
            for raw_pid in item.parent_exploration_ids
            if raw_pid and (clean_pid := raw_pid.strip().lstrip("#"))
        )
    )
    prov_pid = (item.provisioned_from_parent_id or "").strip().lstrip("#")
    anchor_ids = tuple(dict.fromkeys((*unique_parents, *((prov_pid,) if prov_pid else ()))))
    raw_ws = (item.code_workspace_path or "").strip()
    if not raw_ws:
        return False
    ws_path = Path(raw_ws)

    if not ws_path.is_dir():
        if eid:
            patch_path = pool.item_directory(eid) / WORKSPACE_PATCH_FILENAME
            if patch_path.is_file():
                meta = read_archived_patch_metadata(patch_path)
                if meta.is_unpopulated_workspace:
                    return True
                if meta.is_clean_checkout and anchor_ids:
                    for aid in anchor_ids:
                        with suppress(FileNotFoundError, KeyError):
                            if pool.get(aid).status in ("mature", "reference"):
                                return True
        return False

    if not is_populated_checkout_directory(ws_path):
        return True

    if not (ws_path / ".git").exists() and not list_non_ignored_workspace_files(
        ws_path,
        skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
        ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
        skip_egg_info=True,
    ):
        return True

    cand_fp = compute_workspace_fingerprint(ws_path)
    if not anchor_ids:
        # Independent root: detect clean untouched import commit (0 tracked/untracked deltas)
        # or exact fingerprint parity with `#0`.
        if (ws_path / ".git").exists():
            try:
                rev_cnt = subprocess.run(
                    ["git", "-C", str(ws_path), "rev-list", "--count", "HEAD"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                if rev_cnt.returncode == 0 and rev_cnt.stdout.strip() == "1":
                    git_deltas = collect_git_ref_file_deltas(ws_path, diff_ref="HEAD")
                    if (
                        git_deltas is not None
                        and len(git_deltas[0]) == 0
                        and len(git_deltas[1]) == 0
                    ):
                        return True
            except (OSError, subprocess.SubprocessError):
                pass
        with suppress(FileNotFoundError, KeyError):
            base_item = pool.get(BASELINE_ID)
            base_ws = (
                Path(base_item.code_workspace_path)
                if base_item.code_workspace_path
                and is_populated_checkout_directory(base_item.code_workspace_path)
                else None
            )
            base_fp = (
                base_item.verified_workspace_fingerprint
                or (compute_workspace_fingerprint(base_ws) if base_ws is not None else None)
                or base_item.submitted_workspace_fingerprint
            )
            if cand_fp is not None and base_fp is not None and cand_fp == base_fp:
                return True
        return False

    for anchor_id in anchor_ids:
        try:
            parent_item = pool.get(anchor_id)
        except (FileNotFoundError, KeyError):
            continue
        parent_ws = (
            Path(parent_item.code_workspace_path)
            if parent_item.code_workspace_path
            and is_populated_checkout_directory(parent_item.code_workspace_path)
            else None
        )
        parent_fp = (
            parent_item.verified_workspace_fingerprint
            or (compute_workspace_fingerprint(parent_ws) if parent_ws is not None else None)
            or parent_item.submitted_workspace_fingerprint
        )
        if cand_fp is not None and parent_fp is not None and cand_fp == parent_fp:
            return True
        clean_parent_commit = resolve_clean_parent_git_commit(
            ws_path,
            baseline_workspace_path=parent_ws,
            baseline_fingerprint=parent_fp,
        )
        if clean_parent_commit is not None:
            git_deltas = collect_git_ref_file_deltas(ws_path, diff_ref=clean_parent_commit)
            if git_deltas is not None and len(git_deltas[0]) == 0 and len(git_deltas[1]) == 0:
                return True
        elif parent_ws is not None and not same_directory(parent_ws, ws_path):
            modified, deleted_files, created = collect_workspace_tree_file_deltas(
                parent_ws, ws_path
            )
            if len(modified) == 0 and len(deleted_files) == 0 and len(created) == 0:
                return True

    return False


def _attempt_sort_key(path: Path) -> tuple[int, str]:
    stem = path.stem
    tail = stem.rsplit("attempt-", 1)[-1]
    return (int(tail) if tail.isdigit() else 10**9, path.name)


def _build_candidate_structural_ledger(
    pool: ExplorationPool,
    item: ExplorationItem,
    item_dir: Path,
    checkout: Path,
    *,
    diff_coords: dict[str, object],
    is_baseline: bool,
) -> list[str]:
    """Assemble compact factual LOC, baseline-anchor, and retry-variance lines for Step 1."""
    ledger: list[str] = []
    base_item: ExplorationItem | None = None
    if not is_baseline:
        with suppress(FileNotFoundError, KeyError):
            base_item = pool.get(BASELINE_ID, viewer="checker")

    # 1. Cumulative #0 -> #N net LOC and largest modified file LOC
    if checkout.is_dir() and is_populated_checkout_directory(checkout):
        base_lines: int | None = None
        if base_item is not None and base_item.code_workspace_path:
            base_ws = Path(base_item.code_workspace_path)
            if base_ws.is_dir() and is_populated_checkout_directory(base_ws):
                base_fp = collect_workspace_code_footprint(
                    base_ws,
                    workspace_fingerprint=(
                        base_item.verified_workspace_fingerprint
                        or base_item.submitted_workspace_fingerprint
                    ),
                )
                raw_bt = base_fp.get("total_lines")
                if isinstance(raw_bt, int):
                    base_lines = raw_bt
        fp = collect_workspace_code_footprint(checkout, baseline_total_lines=base_lines)
        tot_l = fp.get("total_lines")
        delta_l = fp.get("delta_vs_baseline_lines")
        largest_mod: tuple[int, str] | None = None
        raw_changed = diff_coords.get("changed_file_coordinates")
        if isinstance(raw_changed, Sequence):
            for row in raw_changed:
                if not isinstance(row, str) or "`" not in row:
                    continue
                parts = row.split("`")
                if len(parts) < 2 or not (rel := parts[1].strip()):
                    continue
                target_f = checkout / rel
                if target_f.is_file():
                    with suppress(OSError, UnicodeError):
                        ln_cnt = sum(1 for _ in target_f.open("rb"))
                        if largest_mod is None or ln_cnt > largest_mod[0]:
                            largest_mod = (ln_cnt, rel)
        if largest_mod is None:
            raw_top = fp.get("top_largest_files")
            if isinstance(raw_top, list) and raw_top and isinstance(raw_top[0], tuple):
                largest_mod = (int(raw_top[0][1]), str(raw_top[0][0]))
        if isinstance(tot_l, int) and tot_l > 0:
            delta_s = (
                f" ({'+' if delta_l >= 0 else ''}{delta_l}L vs `#0`)"
                if isinstance(delta_l, int)
                else ""
            )
            mod_s = (
                f"; largest modified file: `{largest_mod[1]}` ({largest_mod[0]}L)"
                if largest_mod is not None
                else ""
            )
            ledger.append(f"Code footprint: {tot_l}L total{delta_s}{mod_s}")

    # 2. Missing #0 baseline anchor note (strictly objective; author expectations live in Step 2)
    checker_results = item.results_for_viewer("checker")
    if not is_baseline and base_item is not None:
        base_labels = {
            r.label.strip().lower() for r in base_item.results_for_viewer("checker") if r.label
        } | {m.condition.strip().lower() for m in base_item.measurements if m.condition}
        cand_labels = list(
            dict.fromkeys(
                [r.label.strip() for r in checker_results if r.label and r.label.strip()]
                + [
                    m.condition.strip()
                    for m in item.measurements
                    if m.condition and m.condition.strip()
                ]
            )
        )
        missing_base = [lbl for lbl in cand_labels if lbl.lower() not in base_labels]
        if missing_base:
            ledger.append(
                "Missing `#0` anchor: eval label(s) "
                + ", ".join(f"`{lbl}`" for lbl in missing_base[:6])
                + " have no `#0` baseline run on disk"
            )

    # 3. Same-label retry variance stats (archived attempt-*.json + current results)
    series_vals: dict[tuple[str, str], list[float]] = {}
    if item_dir.is_dir():
        for arch in sorted(
            item_dir.glob("experiment_results.attempt-*.json"), key=_attempt_sort_key
        ):
            with suppress(OSError, ValueError):
                raw_rows = json.loads(arch.read_text(encoding="utf-8", errors="replace"))
                if not isinstance(raw_rows, list):
                    continue
                for raw_rec in raw_rows:
                    if not isinstance(raw_rec, dict):
                        continue
                    lbl = str(raw_rec.get("label") or "").strip()
                    raw_m = raw_rec.get("metrics")
                    if not lbl or not isinstance(raw_m, dict):
                        continue
                    for mk, mv in raw_m.items():
                        if isinstance(mv, int | float) and not isinstance(mv, bool):
                            series_vals.setdefault((lbl, str(mk)), []).append(float(mv))
    for rec in checker_results:
        lbl = rec.label.strip()
        if not lbl:
            continue
        for mk, mv in rec.metrics.items():
            series_vals.setdefault((lbl, mk), []).append(float(mv))
    retry_parts = [
        f"`[{lbl}]` {mk} (runs={len(vals)}, {min(vals):g}..{max(vals):g}, latest={vals[-1]:g})"
        for (lbl, mk), vals in series_vals.items()
        if len(vals) >= 2
    ]
    if retry_parts:
        ledger.append("Same-label retry stats: " + "; ".join(retry_parts[:6]))

    # 4. Settled sibling distribution under the candidate's evaluated label(s)
    cand_label_metrics: list[tuple[str, str]] = list(
        dict.fromkeys(
            (rec.label.strip(), mk)
            for rec in checker_results
            if rec.label.strip()
            for mk in rec.metrics
        )
    )
    if cand_label_metrics:
        sibling_vals: dict[tuple[str, str], list[float]] = {}
        wanted_lower = {(lbl.lower(), mk): (lbl, mk) for lbl, mk in cand_label_metrics}
        for other in pool.list(viewer="checker"):
            if other.exploration_id == item.exploration_id or other.status not in (
                "mature",
                "reference",
                "retired",
            ):
                continue
            latest_by_label: dict[str, dict[str, float]] = {}
            for orec in other.results_for_viewer("checker"):
                olbl = orec.label.strip().lower()
                if (
                    not olbl
                    or orec.early_stopped
                    or (orec.checks and not all(orec.checks.values()))
                ):
                    continue
                latest_by_label[olbl] = {mk: float(mv) for mk, mv in orec.metrics.items()}
            for olbl, metrics_map in latest_by_label.items():
                for mk, mv in metrics_map.items():
                    if (canon := wanted_lower.get((olbl, mk))) is not None:
                        sibling_vals.setdefault(canon, []).append(mv)
        sib_parts = [
            f"`[{lbl}]` {mk} (n={len(vals)}, min={min(vals):g}, "
            f"median={median(vals):g}, max={max(vals):g})"
            for (lbl, mk) in cand_label_metrics
            if len(vals := sibling_vals.get((lbl, mk), [])) >= 2
        ]
        if sib_parts:
            ledger.append("Settled sibling distribution: " + "; ".join(sib_parts[:6]))

    return ledger


def _safe_node_token(exploration_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in exploration_id) or "item"


def persist_checker_verdict(
    history_dir: Path,
    verdict: PublicationVerdict,
    *,
    checker_name: str,
    checker_model: str = "",
    submission_token: str = "",
    stop_confirmation: TaskStopConfirmation | None = None,
) -> Path:
    """Atomically append one durable verdict record to `<history_dir>/node-<id>.jsonl`."""
    history_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = (history_dir / f"node-{_safe_node_token(verdict.exploration_item_id)}.jsonl").resolve()
    with _VERDICT_APPEND_LOCK:
        prior = load_prior_checker_verdicts(history_dir, verdict.exploration_item_id)
        row: dict[str, object] = {
            "round": len(prior) + 1,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "checker": checker_name,
            "model": checker_model,
            "outcome": verdict.outcome,
            "next_step": verdict.next_step,
            "feedback": verdict.feedback,
            "reason": verdict.reason,
        }
        if verdict.falsified_landmark_labels:
            row["falsified_landmark_labels"] = list(verdict.falsified_landmark_labels)
        if verdict.recalibration_targets:
            row["recalibration_targets"] = list(verdict.recalibration_targets)
        if submission_token.strip():
            row["submission_token"] = submission_token.strip()
        if stop_confirmation is not None:
            row["stop_confirmation"] = stop_confirmation.model_dump(mode="json")
        encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, encoded)
        finally:
            os.close(fd)
    return path


def find_persisted_checker_verdict(
    history_dir: Path,
    exploration_id: str,
    submission_token: str,
) -> tuple[PublicationVerdict, TaskStopConfirmation | None, str, str | None] | None:
    """Look up a previously persisted verdict matching `(exploration_id, submission_token)`."""
    cleaned_token = submission_token.strip()
    if not cleaned_token:
        return None
    for row in reversed(load_prior_checker_verdicts(history_dir, exploration_id)):
        if str(row.get("submission_token") or "").strip() != cleaned_token:
            continue
        with suppress(ValidationError, TypeError, ValueError):
            raw_falsified = row.get("falsified_landmark_labels")
            raw_recal = row.get("recalibration_targets")
            verdict = PublicationVerdict.model_validate(
                {
                    "exploration_item_id": exploration_id,
                    "next_step": row.get("next_step"),
                    "outcome": row.get("outcome"),
                    "feedback": row.get("feedback"),
                    "reason": row.get("reason"),
                    "falsified_landmark_labels": (
                        list(raw_falsified) if isinstance(raw_falsified, list) else []
                    ),
                    "recalibration_targets": (
                        list(raw_recal) if isinstance(raw_recal, list) else []
                    ),
                }
            )
            raw_stop = row.get("stop_confirmation")
            stop_conf = (
                TaskStopConfirmation.model_validate(raw_stop)
                if isinstance(raw_stop, dict)
                else None
            )
            checker_name = (
                str(row.get("checker") or "checkers/checker-replay").strip()
                or "checkers/checker-replay"
            )
            raw_model = str(row.get("model") or "").strip() or None
            return verdict, stop_conf, checker_name, raw_model
    return None


def load_prior_checker_verdicts(
    history_dir: Path,
    exploration_id: str,
) -> list[dict[str, object]]:
    """Load persisted prior Checker rounds for `exploration_id` in chronological order."""
    path = history_dir / f"node-{_safe_node_token(exploration_id)}.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, object]] = []
    with suppress(OSError, UnicodeError):
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            with suppress(ValueError):
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    rows.append(parsed)
    return rows


def _write_prior_checker_feedback_file(
    history_dir: Path,
    *,
    exploration_id: str,
    extra_feedback: Sequence[str] = (),
) -> Path | None:
    """Write a post-inspection Markdown summary of prior Checker rounds when re-reviewing a node."""
    prior_rows = load_prior_checker_verdicts(history_dir, exploration_id)
    extra_clean = [note.strip() for note in extra_feedback if note and note.strip()]
    if not prior_rows and not extra_clean:
        return None
    lines = [
        f"# Prior Checker Review History for Candidate #{exploration_id}",
        "",
        "Open this file only after inspecting the current code and raw artifacts directly.",
        "Use it to keep standards consistent across review rounds and avoid ping-ponging the Explorer.",
    ]
    for row in prior_rows:
        lines.extend(
            [
                "",
                f"## Round {row.get('round', '?')} ({row.get('outcome', '')} -> {row.get('next_step', '')})",
                f"- Feedback given to Explorer: {row.get('feedback', '')}",
                f"- Firsthand basis: {row.get('reason', '')}",
            ]
        )
    if extra_clean:
        lines.extend(["", "## Additional Prior Review Notes", *[f"- {n}" for n in extra_clean]])
    out_path = (history_dir / f"node-{_safe_node_token(exploration_id)}-prior.md").resolve()
    write_private_text(out_path, "\n".join(lines).rstrip() + "\n")
    return out_path


def _write_candidate_author_claim_file(
    claims_dir: Path,
    *,
    spec: PublicationCandidateSpec,
    item: ExplorationItem,
    agent_name: str = "checker",
) -> Path:
    """Persist untrusted author plan, expectation, and claim text outside Screen-1."""
    safe_agent = (
        "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in agent_name) or "checker"
    )
    claim_path = (
        claims_dir / f"candidate-{safe_agent}-{_safe_node_token(spec.exploration_id)}.md"
    ).resolve()
    sections = [
        f"# Untrusted Author Plan, Expectation & Claims to Reconcile: Candidate #{spec.exploration_id} ({item.name})",
        "",
        "## Author Original Plan & Expectation",
        item.description.strip() or "(none supplied)",
        *(
            ["", "## Stated Expected Outcome", item.expected_outcome.strip()]
            if (getattr(item, "expected_outcome", None) or "").strip()
            else []
        ),
        "",
        "## Author Claim Summary",
        spec.author_claim_headline.strip() or "(none supplied)",
    ]
    if item.target_metrics:
        achieved_by_key: dict[tuple[str, str], float] = {}
        for m in item.measurements:
            if m.value is not None:
                achieved_by_key[m.condition.strip().lower(), m.metric.strip().lower()] = float(
                    m.value
                )
        for rec in item.results_for_viewer("checker"):
            lbl_low = rec.label.strip().lower()
            for k, v in rec.metrics.items():
                achieved_by_key[lbl_low, k.strip().lower()] = float(v)
        target_rows: list[str] = []
        for tm in item.target_metrics:
            if tm.expected_value is None:
                continue
            val = achieved_by_key.get((tm.condition.strip().lower(), tm.metric.strip().lower()))
            u_s = f" {tm.unit}" if tm.unit else ""
            ach_s = f"{val:g}{u_s}" if val is not None else "not measured"
            target_rows.append(
                f"- `{tm.condition} / {tm.metric}`: expected {tm.expected_value:g}{u_s}, achieved {ach_s}"
            )
        if target_rows:
            sections.extend(["", "## Declared Target vs Achieved", *target_rows])
    if item.causal_notes.strip():
        sections.extend(["", "## Author Causal Notes", item.causal_notes.strip()])
    write_private_text(claim_path, "\n".join(sections).rstrip() + "\n")
    return claim_path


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
    target.parent.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    provision_workspace_checkout_readonly(source_workspace, target)
    return target


def _extract_path_candidates_from_mapping(payload: dict[str, object]) -> list[str]:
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
    """Scan active Checker JSONL transcripts for read/inspect file path clues."""
    clues: list[str] = []
    seen: set[str] = set()
    for name, args in iter_transcript_tool_calls(transcript_paths):
        if len(clues) >= limit:
            break
        low_name = name.strip().lower().rsplit(".", 1)[-1].rsplit(":", 1)[-1]
        if low_name not in READ_TOOL_TOKENS:
            continue
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if isinstance(args, dict):
            for candidate in _extract_path_candidates_from_mapping(args):
                cleaned = candidate.strip()
                if cleaned and cleaned not in seen and len(clues) < limit:
                    seen.add(cleaned)
                    clues.append(cleaned)
    return tuple(clues)
