# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, minimal `WatchdogDecision` action contract, and universal seat resolution."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError, field_validator

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage.store import resolve_canonical_member_target
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import task_state
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    filter_non_report_primary_paths,
    read_agent_state_rows,
)
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workgroup import Workgroup

from .checkpoint import (
    MAX_PATROL_INTERVAL_SECONDS,
    MIN_PATROL_INTERVAL_SECONDS,
    normalize_watchdog_member_key,
)

if TYPE_CHECKING:
    from .workflow import SidecarWatchdogWorkflow

__all__ = [
    "AuditorAgent",
    "CoordinatorAgent",
    "NodeInvalidation",
    "SeatRestart",
    "WatchdogDecision",
    "WatchdogMessage",
    "WatchdogRoleQuota",
    "resolve_steerable_target_members",
    "resolve_target_task_declaration_path",
]


class WatchdogMessage(BaseModel):
    """Direct natural human message to any seat (queued at step boundary unless `urgent=True`)."""

    model_config = ConfigDict(extra="forbid")

    target: SingleLineText = Field(
        description=(
            "Target seat across any role (`explorers/explorer-1`, `experimenters/experimenter-1`, "
            "`checkers/checker-1`, `global/coordinator`, `knowledge/knowledge-1`, "
            "`supervisors/supervisor-1`, or unambiguous short name)."
        ),
    )
    message: RequiredText = Field(
        description=(
            "Direct, plain human guidance stating goals, principles, and firsthand facts "
            "(never machine prefixes like `[Watchdog]` and never line-by-line code patch recipes)."
        ),
    )
    urgent: bool = Field(
        default=False,
        description=(
            "Keep `False` for routine step-boundary queueing. Set `True` ONLY for emergencies "
            "(cheating, infinite loops, or runaway resource/hardware blowup) needing immediate "
            "mid-turn interruption."
        ),
    )

    @field_validator("target", mode="before")
    @classmethod
    def _normalize_target(cls, raw_target: object) -> object:
        if not isinstance(raw_target, str):
            return raw_target
        cleaned = normalize_watchdog_member_key(raw_target)
        if not cleaned:
            raise ValueError("`target` cannot be empty.")
        return cleaned


class NodeInvalidation(BaseModel):
    """Reversible invalidation of a cheating, fake-artifact, or bug-inflated node."""

    model_config = ConfigDict(extra="forbid")

    node_id: SingleLineText = Field(description="Target node ID (e.g. `152` or `#152`).")
    evidence: RequiredText = Field(
        description="Firsthand on-disk evidence proving why this node is invalid (recorded for audit & undo)."
    )

    @field_validator("node_id", mode="before")
    @classmethod
    def _normalize_node_id(cls, raw_id: object) -> object:
        if not isinstance(raw_id, str):
            return raw_id
        cleaned = raw_id.strip().lstrip("#").strip()
        if not cleaned:
            raise ValueError("`node_id` cannot be empty.")
        return cleaned


class SeatRestart(BaseModel):
    """Restart a wedged, looping, or corrupted seat cleanly."""

    model_config = ConfigDict(extra="forbid")

    target: SingleLineText = Field(
        description="Target `<workgroup>/<agent>` (or short name) to restart."
    )
    reason: RequiredText = Field(
        description="Firsthand evidence explaining why this seat is stuck."
    )
    preserve_node: bool = Field(
        default=True,
        description="Keep the seat's active node workspace when `True`; retire and reset when `False`.",
    )
    requires_restudy: bool = Field(
        default=False,
        description="Route a restarted Explorer into primary study before picking new edits.",
    )

    @field_validator("target", mode="before")
    @classmethod
    def _normalize_target(cls, raw_target: object) -> object:
        if not isinstance(raw_target, str):
            return raw_target
        cleaned = normalize_watchdog_member_key(raw_target)
        if not cleaned:
            raise ValueError("`target` cannot be empty.")
        return cleaned


class WatchdogRoleQuota(BaseModel):
    """Halt a low-ROI sidecar (`quota=0`) or repair broken capacity without micromanaging formations."""

    model_config = ConfigDict(extra="forbid")

    role: SingleLineText = Field(
        description=(
            "Target role name (typically `Knowledge` or `Checker` to halt a low-ROI sidecar or "
            "repair broken capacity; never shrink `Explorer` concurrency to micromanage frontline formations)."
        )
    )
    quota: NonNegativeInt | Literal["unlimited"] = Field(
        description="Non-negative integer seat count (`0` stops a low-ROI sidecar) or `'unlimited'`."
    )


class WatchdogDecision(BaseModel):
    """Minimal, composable oversight action set submitted via `submit_watchdog_audit`."""

    model_config = ConfigDict(extra="forbid")

    inspected_paths: list[RequiredText] = Field(
        min_length=1,
        description=(
            "Firsthand primary files inspected on disk during this check-in (source files, raw "
            "`artifacts/`, `transcript.jsonl`, `runtime/eval/workers/`, or `runtime/private_eval/`)."
        ),
    )
    summary: str = Field(
        default="",
        description=(
            "Leave empty (`''`) on healthy routine patrols so no peace-day report file is written "
            "to `watchdog/`. Populate on interventions, severe anomalies, major milestones, or "
            "standalone `--reference` forensic audits."
        ),
    )
    messages: list[WatchdogMessage] = Field(
        default_factory=list,
        description="Direct human messages to any seat (queued by default; `urgent=True` only for emergencies).",
    )
    invalidate_nodes: list[NodeInvalidation] = Field(
        default_factory=list,
        description="Cheating, fake-artifact, or bug-inflated nodes to invalidate with firsthand evidence (reversible).",
    )
    restore_node_ids: list[SingleLineText] = Field(
        default_factory=list,
        description="Node IDs previously invalidated by Watchdog to restore if proved a false positive.",
    )
    restart_seats: list[SeatRestart] = Field(
        default_factory=list,
        description="Stuck or looping seats to restart cleanly.",
    )
    role_quotas: list[WatchdogRoleQuota] = Field(
        default_factory=list,
        description=(
            "Set `quota=0` to halt a low-ROI sidecar or repair broken capacity; never shrink "
            "Explorer concurrency to micromanage frontline formations."
        ),
    )
    upstream_graduation_note: str | None = Field(
        default=None,
        description="Verified ForeRSI platform/runtime bug or gap to record into `upstream_graduation.md`.",
    )
    pause_session_reason: str | None = Field(
        default=None,
        description="Severe anomaly requiring human operator intervention: pauses the session cleanly.",
    )
    next_check_after_seconds: int | None = Field(
        default=None,
        ge=MIN_PATROL_INTERVAL_SECONDS,
        le=MAX_PATROL_INTERVAL_SECONDS,
        description="Gentle patrol interval in seconds until the next scheduled check-in (60-1800s).",
    )

    @property
    def has_intervention(self) -> bool:
        """Return `True` when this decision mutates state, messages a seat, logs a bug, or pauses."""
        return bool(
            self.messages
            or self.invalidate_nodes
            or self.restore_node_ids
            or self.restart_seats
            or self.role_quotas
            or (self.upstream_graduation_note or "").strip()
            or (self.pause_session_reason or "").strip()
        )


class CoordinatorAgent(BaseCoordinatorAgent):
    """Entry `Coordinator` for standalone `sidecar-watchdog` sessions."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(self.submit_task, self.steer_watchdog),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> dict[str, int]:
        """Submit or update the standalone Watchdog oversight task."""
        return await submit_lead_checker_task(
            task_submission,
            submission_file,
            workflow=workflow,
            role_guidance="Allocate `Watchdog` quota >= 1.",
        )

    async def steer_watchdog(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator oversight focus note to `Watchdog`."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            workflow=workflow,
        )


class AuditorAgent(BaseAgent):
    """Continuous full-team and self-auditing resident `Watchdog`."""

    role_name = "Watchdog"
    activity_kind = "oversight"
    enables_knowledge_search = True
    system_template_dir = "auditor"
    audit_tools = ExpectedToolCalls(
        step="watchdog_review",
        tools=frozenset({"submit_watchdog_audit"}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        self.workflow = workflow
        self.pending_decision: WatchdogDecision | None = None
        tools = [register_agent_tool(self.submit_watchdog_audit)]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def extra_system_prompt_context(self) -> dict[str, object]:
        return {"standalone_readonly_mode": self.workflow.attached_parent is None}

    def knowledge_search_roots(self) -> tuple[Path, ...]:
        """Search target session `<session>/knowledge/` plus mounted/inherited knowledge packages."""
        from forersi.workflow_runtimes.knowledge.store import (
            KNOWLEDGE_DIR_NAME,
            discover_effective_session_knowledge_roots,
        )

        roots: list[Path] = []
        target_session = self.workflow.resolve_target_session_dir()
        candidates: list[Path] = []
        if target_session is not None:
            candidates.append(target_session / KNOWLEDGE_DIR_NAME)
            candidates.extend(discover_effective_session_knowledge_roots(target_session))
        candidates.extend(super().knowledge_search_roots())
        for cand in candidates:
            resolved = cand.expanduser().resolve()
            if resolved.is_dir() and not resolved.is_symlink() and resolved not in roots:
                roots.append(resolved)
        return tuple(roots)

    async def submit_watchdog_audit(
        self,
        inspected_paths: list[str],
        summary: str = "",
        *,
        messages: list[WatchdogMessage] | None = None,
        invalidate_nodes: list[NodeInvalidation] | None = None,
        restore_node_ids: list[str] | None = None,
        restart_seats: list[SeatRestart] | None = None,
        role_quotas: list[WatchdogRoleQuota] | None = None,
        upstream_graduation_note: str | None = None,
        pause_session_reason: str | None = None,
        next_check_after_seconds: int | None = None,
    ) -> dict[str, object]:
        """Validate and record the single-step Watchdog decision."""
        self.require_tool_submission("submit_watchdog_audit")
        try:
            decision = WatchdogDecision(
                inspected_paths=inspected_paths,
                summary=summary,
                messages=messages or [],
                invalidate_nodes=invalidate_nodes or [],
                restore_node_ids=restore_node_ids or [],
                restart_seats=restart_seats or [],
                role_quotas=role_quotas or [],
                upstream_graduation_note=upstream_graduation_note,
                pause_session_reason=pause_session_reason,
                next_check_after_seconds=(
                    int(next_check_after_seconds) if next_check_after_seconds is not None else None
                ),
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for raw_path in decision.inspected_paths:
            if not safe_expanduser(raw_path).exists():
                raise ToolError(f"`inspected_paths` entry `{raw_path}` does not exist on disk.")
        if not filter_non_report_primary_paths(decision.inspected_paths):
            raise ToolError(
                "`inspected_paths` must include at least one firsthand primary file (source code, "
                "raw `artifacts/`, `transcript.jsonl`, or eval script), never summary reports alone."
            )

        if self.workflow.attached_parent is None:
            if decision.has_intervention:
                raise ToolError(
                    "Standalone `--reference` Watchdog runs in read-only forensic mode and cannot "
                    "mutate or message live seats; omit action fields and provide a forensic `summary`."
                )
            if not decision.summary.strip():
                raise ToolError(
                    "Standalone `--reference` mode requires a non-empty `summary` to publish findings."
                )

        if decision.messages or decision.restart_seats:
            alias_map, known_seats = resolve_steerable_target_members(self.workflow)
            allowed_txt = ", ".join(f"`{name}`" for name in known_seats) or "(none active)"

            def _resolve_target(label: str, raw: str) -> str:
                resolved = alias_map.get(raw) or resolve_canonical_member_target(raw, known_seats)
                if resolved is None:
                    raise ToolError(
                        f"`{label}` target `{raw}` is not an active seat. Valid seats: {allowed_txt}."
                    )
                return resolved

            decision = decision.model_copy(
                update={
                    "messages": [
                        WatchdogMessage(
                            target=_resolve_target("messages", entry.target),
                            message=entry.message,
                            urgent=entry.urgent,
                        )
                        for entry in decision.messages
                    ],
                    "restart_seats": [
                        SeatRestart(
                            target=_resolve_target("restart_seats", entry.target),
                            reason=entry.reason,
                            preserve_node=entry.preserve_node,
                            requires_restudy=entry.requires_restudy,
                        )
                        for entry in decision.restart_seats
                    ],
                }
            )

        if decision.restore_node_ids:
            known_backups = self.workflow.checkpoint.invalidated_nodes
            cleaned_restore: list[str] = []
            for raw_id in decision.restore_node_ids:
                nid = raw_id.strip().lstrip("#")
                if nid not in known_backups or known_backups[nid].restored:
                    raise ToolError(
                        f"`restore_node_ids` entry `#{nid}` has no active reversible Watchdog "
                        "invalidation backup."
                    )
                cleaned_restore.append(nid)
            decision = decision.model_copy(update={"restore_node_ids": cleaned_restore})

        self.pending_decision = decision
        self.turn_recorded_intervention = decision.has_intervention
        return {"recorded": True, "has_intervention": decision.has_intervention}


def resolve_steerable_target_members(
    workflow: SidecarWatchdogWorkflow,
) -> tuple[dict[str, str], list[str]]:
    """Return `(alias_to_canonical, sorted_canonical)` covering EVERY seat across ALL roles."""
    alias_map: dict[str, str] = {}
    canonical_names: list[str] = []
    parent = workflow.attached_parent
    target_dir = workflow.resolve_target_session_dir()

    def register(full_name: str, short_name: str) -> None:
        if not full_name:
            return
        if full_name not in canonical_names:
            canonical_names.append(full_name)
        alias_map[full_name] = full_name
        if short_name:
            alias_map.setdefault(short_name, full_name)

    if parent is not None:
        # Coordinator + all parent workgroups + attached sidecar workgroups (Checker, Knowledge).
        if parent.coordinator is not None and not parent.coordinator.agent_runtime.closed:
            register(parent.coordinator.get_full_name(), parent.coordinator.agent_name)
        for wg in tuple(parent.workgroups.values()):
            for member in tuple(wg.agents.values()):
                if not member.agent_runtime.closed and member.state not in (
                    AgentState.RETIRED,
                    AgentState.FAILED,
                ):
                    register(member.get_full_name(), member.agent_name)
        for sub_attr in ("checker_sidecar", "knowledge_live_sidecar"):
            sidecar = getattr(parent, sub_attr, None)
            sub_wf = getattr(sidecar, "subworkflow", None) if sidecar is not None else None
            if sub_wf is not None:
                for wg in tuple(sub_wf.workgroups.values()):
                    for member in tuple(wg.agents.values()):
                        if not member.agent_runtime.closed and member.state not in (
                            AgentState.RETIRED,
                            AgentState.FAILED,
                        ):
                            register(member.get_full_name(), member.agent_name)
                    for saved_name in wg.saved_member_names:
                        if saved_name and not wg.is_member_retired(saved_name):
                            register(f"{wg.workgroup_name}/{saved_name}", saved_name)
            elif sub_attr == "checker_sidecar" and sidecar is not None:
                register("checkers/checker-1", "checker-1")
            elif sub_attr == "knowledge_live_sidecar" and sidecar is not None:
                register("knowledge/knowledge-1", "knowledge-1")
        for driver_attr, wg_name in (("explorers", "explorers"), ("experiments", "experimenters")):
            driver = getattr(parent, driver_attr, None)
            fn = getattr(driver, "active_slot_agent_names", None)
            if callable(fn):
                for short in fn():
                    clean = str(short or "").strip()
                    if clean:
                        register(f"{wg_name}/{clean}", clean)
        if isinstance(parent, LeadCheckerPoolWorkflow):
            lead_wg = getattr(parent, "lead_workgroup_name", "")
            if isinstance(lead_wg, str) and lead_wg:
                for saved_lead in parent.saved_workgroup_member_names(lead_wg):
                    register(f"{lead_wg}/{saved_lead}", saved_lead)

    scan_dirs: list[Path] = []
    if target_dir is not None and target_dir.is_dir():
        scan_dirs.append(target_dir)
        inner_dir = workflow.resolve_managed_inner_session_dir(target_dir)
        if inner_dir is not None and inner_dir.is_dir():
            scan_dirs.append(inner_dir)
    for scan_dir in scan_dirs:
        for row in read_agent_state_rows(scan_dir, include_subworkflows=True):
            state = str(row.get("state") or "").strip().lower()
            wg = str(row.get("workgroup") or "").strip()
            ag = str(row.get("agent") or "").strip()
            full = str(row.get("member") or (f"{wg}/{ag}" if wg and ag else ag)).strip()
            if full and state not in ("retired", "failed") and not full.startswith("watchdogs/"):
                register(full, full.rsplit("/", 1)[-1])

    canonical_names.sort()
    return alias_map, canonical_names


def resolve_target_task_declaration_path(target_dir: Path | None) -> Path | None:
    """Resolve the latest persisted task declaration file inside `target_dir`, if present."""
    if target_dir is None or not target_dir.is_dir():
        return None
    resolved_root = target_dir.resolve()
    rev_num, _ = task_state.read_latest_task_revision_with_number(resolved_root)
    if rev_num > 0:
        cand = resolved_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / f"revision_{rev_num}.json"
        if cand.is_file():
            return cand.resolve()
    for fallback in (
        resolved_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "source_task.md",
        resolved_root / "task.json",
    ):
        if fallback.is_file():
            return fallback.resolve()
    return None
