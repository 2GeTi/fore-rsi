# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, minimal `WatchdogDecision` action contract, and universal seat resolution."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    ValidationError,
    field_validator,
    model_validator,
)

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage.store import resolve_canonical_member_target
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.coordinator_agent import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
)
from forersi.workflow_runtimes.exploration_pool import task_state
from forersi.workflow_runtimes.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    filter_non_report_primary_paths,
    read_agent_state_rows,
    read_pool_items_safe,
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

type _WatchdogTargetLayer = Literal["inner", "outer"]

__all__ = [
    "CoordinatorAgent",
    "NodeInvalidation",
    "SeatRestart",
    "WatchdogAgent",
    "WatchdogDecision",
    "WatchdogMessage",
    "WatchdogRoleQuota",
    "resolve_target_task_declaration_path",
]


def _parse_layered_ref(
    raw_value: str,
    explicit_layer: _WatchdogTargetLayer | None = None,
    *,
    strip_hash: bool = False,
) -> tuple[_WatchdogTargetLayer | None, str]:
    """Parse optional `inner:` / `outer:` prefix alongside an explicit `layer` field."""
    cleaned = normalize_watchdog_member_key(raw_value)
    prefix_layer: _WatchdogTargetLayer | None = None
    low = cleaned.lower()
    if low.startswith("inner:"):
        prefix_layer = "inner"
        cleaned = cleaned[6:].strip()
    elif low.startswith("outer:"):
        prefix_layer = "outer"
        cleaned = cleaned[6:].strip()
    if strip_hash:
        cleaned = cleaned.lstrip("#").strip()
    if prefix_layer is not None and explicit_layer is not None and prefix_layer != explicit_layer:
        raise ValueError(
            f"Conflicting layer prefix `{prefix_layer}:` and explicit `layer={explicit_layer!r}`."
        )
    return (explicit_layer or prefix_layer), cleaned


class WatchdogMessage(BaseModel):
    """Direct natural human message to any seat (queued at step boundary unless `urgent=True`)."""

    model_config = ConfigDict(extra="forbid")

    target: SingleLineText = Field(
        description=(
            "Target seat across any role (`explorers/explorer-1`, `experimenters/experimenter-1`, "
            "`checkers/checker-1`, `global/coordinator`, `knowledge/knowledge-1`, "
            "`supervisors/supervisor-1`, or unambiguous short name; optionally prefixed with "
            "`inner:` or `outer:` on two-layer `rsi-default` runs)."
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
            "Keep `False` for routine step-boundary queueing. Set `True` immediately whenever "
            "waiting for the next step boundary would waste real work (cheating, infinite loops, "
            "runaway resource/hardware blowup, active peer duplication, `STUDY` pileups starving "
            "experiments, or Explorers looping `schedule` timers inside `REFLECT`/`STUDY`/"
            "`SELECT_DIRECTION`)."
        ),
    )
    layer: _WatchdogTargetLayer | None = Field(
        default=None,
        description="Optional layer scope (`'inner'` or `'outer'`) on two-layer `rsi-default` runs.",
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

    @model_validator(mode="after")
    def _extract_layer_prefix(self) -> Self:
        layer, target = _parse_layered_ref(self.target, self.layer)
        if not target:
            raise ValueError("`target` cannot be empty.")
        self.layer = layer
        self.target = target
        return self


class NodeInvalidation(BaseModel):
    """Reversible invalidation of a cheating, fake-artifact, or bug-inflated node."""

    model_config = ConfigDict(extra="forbid")

    node_id: SingleLineText = Field(
        description=(
            "Target node ID (e.g. `152`, `#152`, or `inner:#2` / `outer:#2` on two-layer runs)."
        )
    )
    evidence: RequiredText = Field(
        description="Firsthand on-disk evidence proving why this node is invalid (recorded for audit & undo)."
    )
    layer: _WatchdogTargetLayer | None = Field(
        default=None,
        description="Target pool layer (`'inner'` for task node, `'outer'` for workflow candidate) on two-layer `rsi-default` runs.",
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

    @model_validator(mode="after")
    def _extract_layer_prefix(self) -> Self:
        layer, nid = _parse_layered_ref(self.node_id, self.layer, strip_hash=True)
        if not nid:
            raise ValueError("`node_id` cannot be empty.")
        self.layer = layer
        self.node_id = nid
        return self


class SeatRestart(BaseModel):
    """Restart a wedged, looping, or corrupted seat cleanly."""

    model_config = ConfigDict(extra="forbid")

    target: SingleLineText = Field(
        description="Target `<workgroup>/<agent>` (or short name, optionally prefixed with `inner:` / `outer:`) to restart."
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
    layer: _WatchdogTargetLayer | None = Field(
        default=None,
        description="Optional target layer (`'inner'` or `'outer'`) on two-layer `rsi-default` runs.",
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

    @model_validator(mode="after")
    def _extract_layer_prefix(self) -> Self:
        layer, target = _parse_layered_ref(self.target, self.layer)
        if not target:
            raise ValueError("`target` cannot be empty.")
        self.layer = layer
        self.target = target
        return self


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
    layer: _WatchdogTargetLayer | None = Field(
        default=None,
        description="Target layer (`'inner'` or `'outer'`) on two-layer `rsi-default` runs (required for `Checker`).",
    )


class WatchdogDecision(BaseModel):
    """Minimal, composable oversight action set submitted via `submit_watchdog_audit`."""

    model_config = ConfigDict(extra="forbid")

    inspected_paths: list[RequiredText] = Field(
        min_length=1,
        description=(
            "Firsthand primary files inspected on disk during this check-in (source files, raw "
            "`artifacts/`, `transcript.jsonl`, `runtime/eval/workers/`, or the isolated holdout "
            "directory `.private_eval/<session>/`)."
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
    max_concurrent_direction_selections: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional dynamic concurrency cap for Explorer `SELECT_DIRECTION` turns (defaults to "
            "`2`; lower to `1` if simultaneous direction claims collide on a tight bottleneck, or "
            "raise to `3`-`6` when domains/sub-problems are cleanly orthogonal)."
        ),
    )
    upstream_graduation_note: str | None = Field(
        default=None,
        description="Verified ForeRSI platform/runtime bug or gap to record into `upstream_issues.md`.",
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
            or self.max_concurrent_direction_selections is not None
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


class WatchdogAgent(BaseAgent):
    """Continuous full-team and self-auditing resident `Watchdog`."""

    role_name = "Watchdog"
    activity_kind = "oversight"
    enables_knowledge_search = True
    system_template_dir = "watchdog"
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
        max_concurrent_direction_selections: int | None = None,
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
                max_concurrent_direction_selections=(
                    int(max_concurrent_direction_selections)
                    if max_concurrent_direction_selections is not None
                    else None
                ),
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

        target_dir = self.workflow.resolve_target_session_dir()
        inner_dir = self.workflow.resolve_managed_inner_session_dir(target_dir)

        if decision.messages or decision.restart_seats:
            targets = _resolve_steerable_target_members(self.workflow)
            has_inner = inner_dir is not None and inner_dir.is_dir()

            def _format_layer_seats(layer_name: _WatchdogTargetLayer) -> str:
                seats = targets.inner_seats if layer_name == "inner" else targets.outer_seats
                return ", ".join(f"`{name}`" for name in seats) or "(none active)"

            def _resolve_layered_target(
                label: str,
                raw: str,
                explicit_layer: _WatchdogTargetLayer | None,
            ) -> tuple[_WatchdogTargetLayer, str]:
                if explicit_layer is not None:
                    if explicit_layer == "inner" and not has_inner:
                        raise ToolError(
                            f"`{label}` specified `layer='inner'`, but this session has no managed inner session."
                        )
                    aliases = (
                        targets.inner_aliases
                        if explicit_layer == "inner"
                        else targets.outer_aliases
                    )
                    seats = (
                        targets.inner_seats if explicit_layer == "inner" else targets.outer_seats
                    )
                    resolved = aliases.get(raw) or resolve_canonical_member_target(raw, seats)
                    if resolved is None:
                        raise ToolError(
                            f"`{label}` target `{raw}` does not belong to the `{explicit_layer}` layer. "
                            f"Valid `{explicit_layer}` seats: {_format_layer_seats(explicit_layer)}."
                        )
                    return explicit_layer, resolved

                outer_match = targets.outer_aliases.get(raw) or resolve_canonical_member_target(
                    raw, targets.outer_seats
                )
                inner_match = (
                    targets.inner_aliases.get(raw)
                    or resolve_canonical_member_target(raw, targets.inner_seats)
                    if has_inner
                    else None
                )
                if outer_match is not None and inner_match is not None:
                    raise ToolError(
                        f"`{label}` target `{raw}` exists in both outer (`{outer_match}`) and inner "
                        f"(`{inner_match}`) layers; specify `inner:{raw}` or `outer:{raw}` "
                        f"(or `layer='inner'` / `layer='outer'`)."
                    )
                if outer_match is not None:
                    return "outer", outer_match
                if inner_match is not None:
                    return "inner", inner_match
                if has_inner:
                    raise ToolError(
                        f"`{label}` target `{raw}` is not an active seat. "
                        f"Outer seats: {_format_layer_seats('outer')}; "
                        f"inner seats: {_format_layer_seats('inner')}."
                    )
                raise ToolError(
                    f"`{label}` target `{raw}` is not an active seat. "
                    f"Valid seats: {_format_layer_seats('outer')}."
                )

            resolved_messages: list[WatchdogMessage] = []
            for entry in decision.messages:
                resolved_layer, resolved_seat = _resolve_layered_target(
                    "messages", entry.target, entry.layer
                )
                resolved_messages.append(
                    WatchdogMessage(
                        target=resolved_seat,
                        message=entry.message,
                        urgent=entry.urgent,
                        layer=resolved_layer,
                    )
                )

            resolved_restarts: list[SeatRestart] = []
            for entry in decision.restart_seats:
                resolved_layer, resolved_seat = _resolve_layered_target(
                    "restart_seats", entry.target, entry.layer
                )
                preemptable = _preemptable_roles_for_layer(
                    self.workflow,
                    resolved_layer,
                    target_dir=target_dir,
                    inner_dir=inner_dir,
                )
                role_map = targets.inner_roles if resolved_layer == "inner" else targets.outer_roles
                seat_role = _infer_role_from_seat(resolved_seat, role_map.get(resolved_seat, ""))
                if seat_role not in preemptable:
                    allowed_roles = ", ".join(f"`{r}`" for r in sorted(preemptable)) or "(none)"
                    raise ToolError(
                        f"`restart_seats` cannot restart `{resolved_layer}:{resolved_seat}` "
                        f"(role `{seat_role or 'unknown'}`); only preemptable roles ({allowed_roles}) "
                        f"can be restarted on the `{resolved_layer}` layer. Use `messages` instead."
                    )
                resolved_restarts.append(
                    SeatRestart(
                        target=resolved_seat,
                        reason=entry.reason,
                        preserve_node=entry.preserve_node,
                        requires_restudy=entry.requires_restudy,
                        layer=resolved_layer,
                    )
                )

            decision = decision.model_copy(
                update={
                    "messages": resolved_messages,
                    "restart_seats": resolved_restarts,
                }
            )

        if decision.invalidate_nodes:
            outer_ids = (
                {it.exploration_id for it in read_pool_items_safe(target_dir) if it.exploration_id}
                if (inner_dir is not None and target_dir is not None)
                else set()
            )
            inner_ids = (
                {it.exploration_id for it in read_pool_items_safe(inner_dir) if it.exploration_id}
                if inner_dir is not None
                else set()
            )
            resolved_invalidations: list[NodeInvalidation] = []
            for entry in decision.invalidate_nodes:
                if entry.node_id == BASELINE_ID:
                    raise ToolError(
                        f"Cannot invalidate baseline node `#{BASELINE_ID}` via `invalidate_nodes`; "
                        "message `Explorer`/`Experimenter` (or `Coordinator`) to recalibrate `#0` instead."
                    )
                layer: _WatchdogTargetLayer = entry.layer or "outer"
                if inner_dir is not None and entry.layer is None:
                    in_outer, in_inner = entry.node_id in outer_ids, entry.node_id in inner_ids
                    if in_inner and not in_outer:
                        layer = "inner"
                    elif in_outer and not in_inner:
                        layer = "outer"
                    elif in_inner and in_outer:
                        raise ToolError(
                            f"Node `#{entry.node_id}` exists in both outer and inner pools; "
                            f"specify `layer='inner'` (task node) or `layer='outer'` (workflow candidate)."
                        )
                    else:
                        raise ToolError(
                            f"Node `#{entry.node_id}` was not found in either outer or inner exploration pools."
                        )
                resolved_invalidations.append(entry.model_copy(update={"layer": layer}))
            decision = decision.model_copy(update={"invalidate_nodes": resolved_invalidations})

        if decision.role_quotas:
            resolved_quotas: list[WatchdogRoleQuota] = []
            for entry in decision.role_quotas:
                q_layer: _WatchdogTargetLayer = entry.layer or "outer"
                if inner_dir is not None and entry.layer is None:
                    if entry.role in ("Explorer", "Experimenter", "Knowledge"):
                        q_layer = "inner"
                    elif entry.role in ("Supervisor", "Watchdog"):
                        q_layer = "outer"
                    elif entry.role == "Checker":
                        raise ToolError(
                            "Both outer and inner sessions run a `Checker`; specify "
                            "`layer='inner'` or `layer='outer'` on `WatchdogRoleQuota`."
                        )
                resolved_quotas.append(entry.model_copy(update={"layer": q_layer}))
            decision = decision.model_copy(update={"role_quotas": resolved_quotas})

        if decision.restore_node_ids:
            known_backups = self.workflow.checkpoint.invalidated_nodes
            cleaned_restore: list[str] = []
            for raw_id in decision.restore_node_ids:
                try:
                    req_layer, nid = _parse_layered_ref(raw_id, strip_hash=True)
                except ValueError as err:
                    raise ToolError(str(err)) from err
                active_matches: list[str] = []
                if req_layer is not None:
                    key_cand = f"{req_layer}:{nid}"
                    if key_cand in known_backups and not known_backups[key_cand].restored:
                        active_matches.append(key_cand)
                    elif (
                        req_layer == "outer"
                        and nid in known_backups
                        and not known_backups[nid].restored
                        and known_backups[nid].layer == "outer"
                    ):
                        active_matches.append(nid)
                else:
                    if nid in known_backups and not known_backups[nid].restored:
                        active_matches.append(nid)
                    else:
                        active_matches.extend(
                            key
                            for key, backup in known_backups.items()
                            if not backup.restored and backup.node_id == nid
                        )
                if not active_matches:
                    raise ToolError(
                        f"`restore_node_ids` entry `{raw_id}` has no active reversible Watchdog "
                        "invalidation backup."
                    )
                if len(active_matches) > 1:
                    raise ToolError(
                        f"`restore_node_ids` entry `#{nid}` matches multiple layers "
                        f"({active_matches}); specify `'inner:#{nid}'` or `'outer:#{nid}'`."
                    )
                cleaned_restore.append(active_matches[0])
            decision = decision.model_copy(update={"restore_node_ids": cleaned_restore})

        self.pending_decision = decision
        self.turn_recorded_intervention = decision.has_intervention
        return {"recorded": True, "has_intervention": decision.has_intervention}


_WORKGROUP_TO_ROLE: dict[str, str] = {
    "explorers": "Explorer",
    "experimenters": "Experimenter",
    "supervisors": "Supervisor",
    "maintainers": "Maintainer",
    "checkers": "Checker",
    "knowledge": "Knowledge",
    "watchdogs": "Watchdog",
}


@dataclass(frozen=True, slots=True)
class _SteerableTargetMembers:
    """Layer-aware index of steerable seats across outer and optional managed inner sessions."""

    outer_aliases: dict[str, str]
    outer_seats: tuple[str, ...]
    outer_roles: dict[str, str]
    inner_aliases: dict[str, str] = field(default_factory=dict)
    inner_seats: tuple[str, ...] = ()
    inner_roles: dict[str, str] = field(default_factory=dict)

    @property
    def all_seats(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.outer_seats) | set(self.inner_seats)))


def _infer_role_from_seat(canonical_seat: str, explicit_role: str = "") -> str:
    if cleaned := explicit_role.strip():
        return cleaned
    wg, _, short = canonical_seat.lower().partition("/")
    if canonical_seat.lower() == "global/coordinator" or short == "coordinator":
        return "Coordinator"
    return _WORKGROUP_TO_ROLE.get(wg, "")


def _preemptable_roles_for_layer(
    workflow: SidecarWatchdogWorkflow,
    layer: _WatchdogTargetLayer,
    *,
    target_dir: Path | None,
    inner_dir: Path | None,
) -> frozenset[str]:
    if layer == "inner":
        if inner_dir is None or not inner_dir.is_dir():
            return frozenset()
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

        with suppress(OSError, ValueError, KeyError, TypeError):
            return WorkflowRunner.resolve_saved_workflow_class(
                inner_dir
            ).watchdog_preemptable_role_names
        return frozenset()
    if workflow.attached_parent is not None:
        return workflow.attached_parent.watchdog_preemptable_role_names
    if target_dir is not None and target_dir.is_dir():
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

        with suppress(OSError, ValueError, KeyError, TypeError):
            return WorkflowRunner.resolve_saved_workflow_class(
                target_dir
            ).watchdog_preemptable_role_names
    return frozenset()


def _resolve_steerable_target_members(
    workflow: SidecarWatchdogWorkflow,
) -> _SteerableTargetMembers:
    """Return layer-aware steerable seats covering EVERY seat across outer and managed inner sessions."""
    outer_aliases: dict[str, str] = {}
    outer_seats: list[str] = []
    outer_roles: dict[str, str] = {}
    inner_aliases: dict[str, str] = {}
    inner_seats: list[str] = []
    inner_roles: dict[str, str] = {}
    parent = workflow.attached_parent
    target_dir = workflow.resolve_target_session_dir()

    def register(
        layer: _WatchdogTargetLayer,
        full_name: str,
        short_name: str,
        *,
        role: str = "",
    ) -> None:
        if not full_name:
            return
        aliases = inner_aliases if layer == "inner" else outer_aliases
        seats = inner_seats if layer == "inner" else outer_seats
        roles = inner_roles if layer == "inner" else outer_roles
        if full_name not in seats:
            seats.append(full_name)
        aliases[full_name] = full_name
        if short_name:
            aliases.setdefault(short_name, full_name)
        resolved_role = _infer_role_from_seat(full_name, role)
        if resolved_role and full_name not in roles:
            roles[full_name] = resolved_role

    if parent is not None:
        # Coordinator + all parent workgroups + attached sidecar workgroups (Checker, Knowledge).
        if parent.coordinator is not None and not parent.coordinator.agent_runtime.closed:
            register(
                "outer",
                parent.coordinator.get_full_name(),
                parent.coordinator.agent_name,
                role=parent.coordinator.role_name,
            )
        for wg in tuple(parent.workgroups.values()):
            for member in tuple(wg.agents.values()):
                if not member.agent_runtime.closed and member.state not in (
                    AgentState.RETIRED,
                    AgentState.FAILED,
                ):
                    register(
                        "outer",
                        member.get_full_name(),
                        member.agent_name,
                        role=member.role_name,
                    )
        for sub_attr in ("checker_sidecar", "knowledge_live_sidecar"):
            sidecar = getattr(parent, sub_attr, None)
            sub_wf = getattr(sidecar, "subworkflow", None) if sidecar is not None else None
            default_sub_role = "Checker" if sub_attr == "checker_sidecar" else "Knowledge"
            if sub_wf is not None:
                for wg in tuple(sub_wf.workgroups.values()):
                    for member in tuple(wg.agents.values()):
                        if not member.agent_runtime.closed and member.state not in (
                            AgentState.RETIRED,
                            AgentState.FAILED,
                        ):
                            register(
                                "outer",
                                member.get_full_name(),
                                member.agent_name,
                                role=member.role_name,
                            )
                    for saved_name in wg.saved_member_names:
                        if saved_name and not wg.is_member_retired(saved_name):
                            register(
                                "outer",
                                f"{wg.workgroup_name}/{saved_name}",
                                saved_name,
                                role=default_sub_role,
                            )
            elif sub_attr == "checker_sidecar" and sidecar is not None:
                register("outer", "checkers/checker-1", "checker-1", role="Checker")
            elif sub_attr == "knowledge_live_sidecar" and sidecar is not None:
                register("outer", "knowledge/knowledge-1", "knowledge-1", role="Knowledge")
        for driver_attr, wg_name, role_label in (
            ("explorers", "explorers", "Explorer"),
            ("experiments", "experimenters", "Experimenter"),
        ):
            driver = getattr(parent, driver_attr, None)
            fn = getattr(driver, "active_slot_agent_names", None)
            if callable(fn):
                for short in fn():
                    clean = str(short or "").strip()
                    if clean:
                        register("outer", f"{wg_name}/{clean}", clean, role=role_label)
        if isinstance(parent, LeadCheckerPoolWorkflow):
            lead_wg = getattr(parent, "lead_workgroup_name", "")
            lead_role = getattr(getattr(parent, "lead_role_cls", None), "role_name", "")
            if isinstance(lead_wg, str) and lead_wg:
                for saved_lead in parent.saved_workgroup_member_names(lead_wg):
                    register("outer", f"{lead_wg}/{saved_lead}", saved_lead, role=lead_role)

    def _scan_dir(layer: _WatchdogTargetLayer, scan_dir: Path) -> None:
        for row in read_agent_state_rows(scan_dir, include_subworkflows=True):
            state = str(row.get("state") or "").strip().lower()
            wg = str(row.get("workgroup") or "").strip()
            ag = str(row.get("agent") or "").strip()
            role = str(row.get("role") or "").strip()
            full = str(row.get("member") or (f"{wg}/{ag}" if wg and ag else ag)).strip()
            if full and state not in ("retired", "failed") and not full.startswith("watchdogs/"):
                register(layer, full, full.rsplit("/", 1)[-1], role=role)

    if target_dir is not None and target_dir.is_dir():
        _scan_dir("outer", target_dir)
        inner_dir = workflow.resolve_managed_inner_session_dir(target_dir)
        if inner_dir is not None and inner_dir.is_dir():
            _scan_dir("inner", inner_dir)
            from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

            with suppress(OSError, ValueError, KeyError, TypeError):
                inner_cls = WorkflowRunner.resolve_saved_workflow_class(inner_dir)
                if getattr(inner_cls, "uses_resident_coordinator", False):
                    register("inner", "global/coordinator", "coordinator", role="Coordinator")
                if "Checker" in getattr(inner_cls, "required_team_role_names", ()) and not any(
                    s.startswith("checkers/") for s in inner_seats
                ):
                    register("inner", "checkers/checker-1", "checker-1", role="Checker")

    outer_seats.sort()
    inner_seats.sort()
    return _SteerableTargetMembers(
        outer_aliases=outer_aliases,
        outer_seats=tuple(outer_seats),
        outer_roles=outer_roles,
        inner_aliases=inner_aliases,
        inner_seats=tuple(inner_seats),
        inner_roles=inner_roles,
    )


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
