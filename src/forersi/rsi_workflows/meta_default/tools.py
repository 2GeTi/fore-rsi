# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers for the Layer-2 `meta-default` meta-workflow (`Coordinator`, `Designer`, `Supervisor`).

Layer 2 uses a dedicated 3-role meta-workflow system without Task-Layer `Explorer` or
`Experimenter` roles:
- `Coordinator`: task intake (`submit_task`), budget governance, and live operator steering.
- `Designer`: exclusive author of candidate workflow directories (`workspaces/<id>-<name>/`),
  handling both cold-start `v1` workflow creation when no initial workflow exists and iterative
  upstream workflow refactoring, with automatic prior-code archival on every modification.
- `Supervisor`: owns continuous live inner-session supervision, full inner workflow runtime
  control (`start`, `steer` [modify + remind], `hot_switch`, `resume`, `relaunch_with_reference`,
  `stop`), pre-cut-in architectural review (`review_workflow_candidate`), and post-run empirical
  `mature` settlement (`submit_supervision_turn`)—acting as the independent reviewer (`Checker`)
  without ever directly editing candidate workflow code.
"""

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from forersi.config import user_pricing_path
from forersi.reporting import BASELINE_ID
from forersi.rsi_workflows import BUILTIN_WORKFLOWS, load_workflow_class
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.experiment_report import (
    ExperimentMetricResult,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.task import (
    TaskSubmission,
    check_team_backends_ready,
    find_unpriced_budget_models,
)
from forersi.workflow_runtimes.types import RequiredText

from .archival import (
    StarterWorkflowKind,
    archive_workflow_revision,
    copy_workflow_tree,
    materialize_starter_workflow,
    sanitize_archive_slug,
)
from .checkpoint import (
    DESIGNERS_WORKGROUP_NAME,
    DesignOrder,
    EvolutionSwitchMode,
)
from .inner_session import (
    DEFAULT_DRAIN_TIMEOUT_SECONDS,
    InnerSessionAction,
    SwitchTier,
    control_inner_session,
)
from .preflight import preflight_workflow_directory

if TYPE_CHECKING:
    from .agents import DesignerAgent, SupervisorAgent
    from .workflow import DefaultMetaWorkflow

__all__ = [
    "CandidateSettlement",
    "DesignerSubmission",
    "EvolutionSwitchMode",
    "SupervisionAction",
    "SupervisionTurnDecision",
    "archive_candidate_snapshot",
    "cancel_design_order",
    "dispatch_design_order",
    "manage_inner_session",
    "prepare_workflow_candidate",
    "register_baseline_workflow",
    "resume_workflow",
    "review_workflow_candidate",
    "steer_supervisor",
    "stop_workflow",
    "submit_supervision_turn",
    "submit_task",
    "submit_workflow_candidate",
]

type SupervisionAction = Literal[
    "observe",
    "settle_candidate",
    "finish_evolution",
]
type CandidateSettlement = Literal["mature", "retired"]


@dataclass(frozen=True, slots=True)
class SupervisionTurnDecision:
    """Validated turn decision submitted by `Supervisor` via `submit_supervision_turn`."""

    action: SupervisionAction
    report_path: Path
    next_check_after_seconds: int = 300
    wake_after_inner_events: int = 1
    active_inner_session: str | None = None
    candidate_id: str | None = None
    settlement: CandidateSettlement | None = None
    analysis_summary: str | None = None
    experiment_summary: str | None = None
    measurements: tuple[ExperimentMetricResult, ...] = ()
    confirmed_stop_condition: str | None = None


@dataclass(frozen=True, slots=True)
class DesignerSubmission:
    """Validated workflow revision submitted by `Designer` via `submit_workflow_candidate`."""

    candidate_id: str
    summary: str
    forward_deduction: str
    recommended_switch_tier: EvolutionSwitchMode
    preflight: dict[str, object]
    archive: dict[str, object]


# ------------------------------------------------------------------
# Coordinator MCP tools
# ------------------------------------------------------------------


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: "DefaultMetaWorkflow",
) -> dict[str, int]:
    """Convert the user's workflow-evolution requirements into a structured meta-task declaration.

    Submit every field on initial intake and on updates. Layer 2 uses a dedicated 3-role
    meta-workflow team (`Coordinator`, `Designer`, `Supervisor`) without `Explorer`,
    `Experimenter`, or separate `Checker` roles (`Supervisor` serves as the independent reviewer
    and inner-workflow lifecycle operator). Allocate flagship reasoning models (`effort='high'`
    or `'xhigh'`) for `Designer` (quota 1) and `Supervisor` (quota 1, preferably a distinct model
    family from `Designer` when available). Omit `Coordinator` from `agent_team.roles`. Set
    `watchdog_interval_seconds` to the supervision polling ceiling (e.g. `300` or `600`) or `null`.
    """
    roles = task_submission.agent_team.roles
    if "Coordinator" in roles:
        raise ToolError(
            "Task declaration was not accepted: omit Coordinator from agent_team.roles "
            "(Coordinator uses the session's entry --harness / --model / --effort)."
        )
    for role_name in roles:
        if role_name not in workflow.agent_scheduler.role_classes:
            available = ", ".join(sorted(workflow.agent_scheduler.role_classes))
            raise ToolError(
                f"Task declaration was not accepted: Unknown agent role {role_name!r}. "
                f"Available meta-workflow roles in `meta-default`: {available} "
                "(do not allocate Task-Layer `Explorer`, `Experimenter`, or `Checker` roles; "
                "`Designer` authors workflow directories and `Supervisor` owns inner lifecycle & review)."
            )

    has_any_lead = any(
        any(item.quota != 0 for item in roles.get(role_name, ()))
        for role_name in ("Supervisor", "Designer")
    )
    if not has_any_lead:
        raise ToolError(
            "Task declaration was not accepted: allocate at least one non-zero quota for "
            "`Supervisor` and `Designer` in `agent_team.roles`."
        )

    effective_roles = workflow.effective_team_roles(roles)
    for required_role in ("Supervisor", "Designer"):
        if not any(item.quota != 0 for item in effective_roles.get(required_role, ())):
            raise ToolError(
                f"Task declaration was not accepted: agent_team.roles.{required_role} "
                "must contain at least one non-zero allocation."
            )

    usage_summary = workflow.collect_usage()
    workflow.task.sync_usage(
        total_tokens=usage_summary.total.total_tokens,
        cost_usd=usage_summary.total.cost_usd,
    )
    if task_submission.constraints.cost_budget is not None and (
        unpriced := find_unpriced_budget_models(workflow, effective_roles, usage_summary)
    ):
        models_text = ", ".join(repr(name) for name in unpriced)
        raise ToolError(
            "Task declaration was not accepted: constraints.cost_budget requires USD pricing "
            f"for every active model, but no rate was found for {models_text}. Configure "
            f"per-1M-token USD rates in {user_pricing_path()} or use constraints.token_budget instead."
        )

    if problem := await check_team_backends_ready(workflow, effective_roles):
        raise ToolError(f"Task declaration was not accepted: {problem}")

    try:
        team = task_submission.agent_team
        async with workflow.agent_scheduler.role_quota_update(
            effective_roles,
            context_window_tokens=team.effective_context_window_tokens,
            auto_compact_percent=team.effective_auto_compact_percent,
        ):
            revision = workflow.task.publish_task(
                task_submission,
                allow_clear_stop=workflow.can_clear_task_stop,
            )
    except ValueError as error:
        raise ToolError(f"Task declaration was not accepted: {error}") from error

    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    workflow.notify_designer_wake()
    return {"revision_number": revision.revision_number}


async def steer_supervisor(
    note: RequiredText,
    *,
    workflow: "DefaultMetaWorkflow",
) -> dict[str, str]:
    """Deliver an immediate operator steering instruction or inner-session focus update to Supervisor.

    Wakes Supervisor immediately if it is waiting between inner-session checks, or steers its active
    turn in place without restarting the evolution session.
    """
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError("Submit a task with `submit_task` before steering Supervisor.")
    await workflow.activate_from_coordinator()
    await workflow.deliver_supervisor_steering(note)
    return {"steered": note}


async def resume_workflow(*, workflow: "DefaultMetaWorkflow") -> dict[str, object]:
    """Resume execution of a paused, stopped, or standby workflow-evolution session."""
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No accepted task exists yet; call submit_task to start evolution.")
    if workflow.task.submissions_closed:
        raise ToolError("This workflow is shutting down and cannot be resumed.")
    if problem := await check_team_backends_ready(workflow):
        raise ToolError(f"Cannot resume workflow: {problem}")
    recorded_stop = workflow.task.recorded_stop
    if recorded_stop is not None:
        if recorded_stop.cause == "operator":
            workflow.task.clear_stop()
        else:
            raise ToolError(
                f"{recorded_stop.reason} Update constraints.time_budget, constraints.token_budget, "
                "constraints.cost_budget, or constraints.stop_conditions with submit_task to continue."
            )
    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    workflow.notify_designer_wake()
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: "DefaultMetaWorkflow",
) -> dict[str, object]:
    """Pause (`finish_task=False`) or conclude (`finish_task=True`) the workflow-evolution session."""
    if workflow.shutting_down:
        return {"stopping": True, "mode": "finished" if finish_task else "paused"}
    mode = workflow.request_operator_stop(reason, finish_task=finish_task)
    return {"stopping": True, "mode": mode, "reason": reason}


# ------------------------------------------------------------------
# Supervisor MCP tools (baseline registration, order dispatch, review, inner lifecycle, & settlement)
# ------------------------------------------------------------------


async def register_baseline_workflow(
    workflow_dir: RequiredText,
    name: RequiredText,
    description: RequiredText,
    profile_markdown: RequiredText,
    target_inner_session: str | None = None,
    target_metrics: list[MetricTarget] | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Snapshot an existing starting workflow as `#0` (`mature`), archive `rev-1`, and write `shared/workflow_profile.md`.

    Use this tool when an initial workflow already exists (`workflow_dir` as an existing directory
    path, `'inference'`, `'default'`, or `'meta-default'`). When NO initial workflow exists yet (cold
    start from scratch), skip `register_baseline_workflow` and instead call
    `dispatch_design_order(parent_exploration_ids=[], ...)` so `Designer` authors `#0` (`v1`) directly.
    Keep `name <= 28` display cells.
    """
    workflow = supervisor.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot register baseline `#0` before a task revision is active.")
    if not workflow.exploration_pool.is_empty():
        base_item = workflow.exploration_pool.get(BASELINE_ID)
        raise ToolError(
            f"Baseline #0 is already registered at {base_item.code_workspace_path}. "
            "Dispatch a design order to `Designer` via `dispatch_design_order` to create #1..#N."
        )

    try:
        submission = ExplorationSubmission(
            name=name,
            description=description,
            parent_exploration_ids=[],
            target_metrics=list(target_metrics or ()),
        )
    except ValidationError as error:
        raise ToolError(f"Invalid baseline metadata: {error}") from error

    source_spec = workflow_dir.strip()
    if source_spec == "cold_start":
        raise ToolError(
            "When no starting workflow exists (`cold_start`), do not register a dummy `#0`; call "
            "`dispatch_design_order(parent_exploration_ids=[], ...)` so `Designer` designs `#0` (`v1`)."
        )
    source_dir: Path | None = None
    if source_spec == "default" and not Path(source_spec).exists():
        source_dir = None
    elif source_spec in BUILTIN_WORKFLOWS and not Path(source_spec).exists():
        source_dir = Path(inspect.getfile(load_workflow_class(source_spec))).resolve().parent
    else:
        candidate_src = Path(source_spec).expanduser()
        if not candidate_src.is_absolute():
            in_session = (workflow.session_directory / candidate_src).resolve()
            candidate_src = in_session if in_session.exists() else candidate_src.resolve()
        else:
            candidate_src = candidate_src.resolve()
        if not candidate_src.is_dir():
            raise ToolError(
                f"Baseline workflow directory does not exist: {candidate_src} "
                "(pass an existing directory path, 'inference', 'default', or 'meta-default', or use "
                "`dispatch_design_order(parent_exploration_ids=[], ...)` for cold-start creation)."
            )
        source_dir = candidate_src

    if target_inner_session and target_inner_session.strip():
        workflow.bind_active_inner_session(target_inner_session.strip())

    cfg = supervisor.agent_runtime.agent_config
    valid_conditions = list(
        dict.fromkeys(m.condition for m in (measurements or ()) if m.status == "valid")
    )
    item = ExplorationItem(
        **submission.model_dump(),
        status="mature",
        experiment_result="succeeded",
        experiment_summary=f"Baseline workflow snapshot ({source_spec}).",
        analysis_summary="Registered starting workflow baseline #0 and high-level workflow profile.",
        measurements=list(measurements or ()),
        adopted_conditions=valid_conditions,
        workgroup_name=supervisor.workgroup.workgroup_name,
        explorer_name=supervisor.agent_name,
        explorer_model=cfg.model,
        checker_name=supervisor.agent_name,
        checker_model=cfg.model,
        workflow_source=source_spec,
    )
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    assigned_id = workflow.exploration_pool.add(
        item,
        task_revision_number=revision.revision_number,
        record_entry=(
            f"# Baseline #0 — {submission.name}\n\n"
            f"- Source spec: `{source_spec}`\n\n{submission.description}\n"
        ),
        workspace_root=workflow.workspaces_directory,
    )
    assert item.code_workspace_path is not None
    snapshot_dir = Path(item.code_workspace_path).resolve()
    if source_dir is not None:
        copy_workflow_tree(source_dir, snapshot_dir)
    else:
        materialize_starter_workflow(snapshot_dir, workflow_slug="evolved-default")

    preflight = await preflight_workflow_directory(
        str(snapshot_dir),
        replay_session_path=workflow.checkpoint.active_inner_session,
        caller=supervisor,
    )
    if not preflight.get("ok"):
        issues = "; ".join(str(x) for x in preflight.get("issues", ()))  # type: ignore[arg-type]
        raise ToolError(f"Baseline workflow at {snapshot_dir} failed preflight: {issues}")

    item_dir = workflow.exploration_pool.item_directory(assigned_id, item.name)
    archive_info = archive_workflow_revision(
        item_dir,
        snapshot_dir,
        parent_dir=snapshot_dir,
        reason="baseline_snapshot",
    )
    workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(workflow.profile_path, profile_markdown.rstrip("\n") + "\n")
    workflow.save_checkpoint()
    return {
        "exploration_id": assigned_id,
        "workspace_path": str(snapshot_dir),
        "profile_path": str(workflow.profile_path),
        "archive": archive_info,
        "preflight": preflight,
    }


async def dispatch_design_order(
    title: RequiredText,
    primary_evidence: RequiredText,
    upstream_root_cause: RequiredText,
    acceptance_criteria: RequiredText,
    symmetric_paths: list[RequiredText] | None = None,
    parent_exploration_ids: list[str] | None = None,
    recommended_switch_tier: EvolutionSwitchMode = "hot_switch",
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Dispatch a non-blocking workflow design or refinement order to `Designer`.

    Supports two modes:
    1. Cold-start initial workflow design (`ExplorationPool` is empty): pass
       `parent_exploration_ids=[]` (or omit it) so `Designer` researches the target task/domain and
       authors `#0` (`v1`) + `shared/workflow_profile.md` from scratch.
    2. Iterative upstream refinement (`#0` already exists): pass `parent_exploration_ids=['0']` (or
       existing parent IDs) and cite primary inner evidence (`session`, node `#ID`s, transcript
       offsets, or source files) so `Designer` builds `#1..#N` asynchronously while `Supervisor`
       continues live inner monitoring uninterrupted.
    """
    workflow = supervisor.workflow
    clean_symmetric = [s.strip() for s in (symmetric_paths or ()) if s.strip()]
    if not clean_symmetric:
        raise ToolError(
            "`symmetric_paths` must list at least one symmetric execution path or sibling state "
            "(for example `['run alongside resume', 'C=1 alongside C=16']`) so `Designer` and "
            "`Supervisor` close the entire mechanism class rather than patching a single point."
        )

    raw_parents = [p.strip() for p in (parent_exploration_ids or ()) if p and p.strip()]
    if workflow.exploration_pool.is_empty():
        if raw_parents:
            raise ToolError(
                "ExplorationPool is currently empty (cold-start mode): pass "
                "`parent_exploration_ids=[]` so `Designer` creates `#0` (`v1`), or call "
                "`register_baseline_workflow` first if an initial workflow already exists."
            )
        if any(
            o.status in ("pending", "in_progress", "awaiting_review", "rework_requested")
            and not o.parent_exploration_ids
            for o in workflow.checkpoint.design_orders
        ):
            raise ToolError("An initial cold-start design order for `#0` is already active.")
        parent_ids: list[str] = []
    else:
        parent_ids = list(dict.fromkeys(raw_parents or [BASELINE_ID]))
        for pid in parent_ids:
            require_candidate_item(workflow, pid)

    workflow.checkpoint.order_sequence += 1
    order_id = f"D{workflow.checkpoint.order_sequence}"
    order = DesignOrder(
        order_id=order_id,
        title=title.strip(),
        parent_exploration_ids=parent_ids,
        primary_evidence=primary_evidence.strip(),
        upstream_root_cause=upstream_root_cause.strip(),
        symmetric_paths=clean_symmetric,
        acceptance_criteria=acceptance_criteria.strip(),
        recommended_switch_tier=recommended_switch_tier,
        status="pending",
    )
    workflow.checkpoint.design_orders.append(order)
    workflow.save_checkpoint()
    workflow.notify_designer_wake()
    return {
        "order_id": order.order_id,
        "status": order.status,
        "parent_exploration_ids": order.parent_exploration_ids,
    }


async def cancel_design_order(
    order_id: RequiredText,
    reason: RequiredText,
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Cancel a `pending` or `rework_requested` `DesignOrder` when newer inner evidence supersedes it."""
    workflow = supervisor.workflow
    clean_id = order_id.strip()
    for idx, order in enumerate(workflow.checkpoint.design_orders):
        if order.order_id == clean_id:
            if order.status not in ("pending", "rework_requested"):
                raise ToolError(
                    f"Design order {clean_id} is `{order.status}` and cannot be cancelled from queue."
                )
            if order.candidate_id and order.candidate_id != BASELINE_ID:
                cand = workflow.exploration_pool.get(order.candidate_id)
                if cand.status == "exploring":
                    archive_candidate_snapshot(workflow, cand, reason="order_cancelled")
                    workflow.exploration_pool.update(
                        order.candidate_id,
                        status="retired",
                        experiment_result="failed",
                        branch_stop_reason=f"Cancelled design order {clean_id}: {reason.strip()}",
                    )
            updated = order.model_copy(
                update={
                    "status": "cancelled",
                    "review_summary": f"Cancelled by Supervisor: {reason.strip()}",
                }
            )
            workflow.checkpoint.design_orders[idx] = updated
            workflow.save_checkpoint()
            return {"order_id": clean_id, "status": "cancelled"}
    raise ToolError(f"Design order {clean_id!r} does not exist.")


async def review_workflow_candidate(
    candidate_id: RequiredText,
    approved: bool,
    summary: RequiredText,
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Execute `Supervisor`'s independent pre-cut-in `Checker` review on a `Designer` candidate.

    Inspect the candidate's unified diff (`explorations/<id>-<name>/workspace.patch` and
    `archive/rev-<k>*.patch`), complete modified files, untouched upstream callers and downstream
    consumers, symmetric paths, resident prompt deltas, and historical-node validation replay before
    deciding:
    - `approved=True`: marks `#ID` `'approved'` so `Supervisor` can immediately deploy it via
      `manage_inner_session` (`start`, `hot_switch`, `resume`, or `relaunch_with_reference`) in the
      same turn.
    - `approved=False`: returns `#ID` (`'exploring'`) to `Designer`'s warm conversation with
      actionable rework instructions (`status='rework_requested'`), while `archive/rev-<k>/`
      preserves the prior code revision intact.
    """
    workflow = supervisor.workflow
    clean_cid = candidate_id.strip()
    item = require_candidate_item(workflow, clean_cid)
    if item.status != "pending_confirmation":
        raise ToolError(
            f"Candidate #{clean_cid} has status={item.status!r}; only candidates submitted by "
            "`Designer` (`status == 'pending_confirmation'`) can be reviewed with "
            "`review_workflow_candidate`."
        )
    if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
        raise ToolError(f"Candidate #{clean_cid} has no workflow directory on disk.")

    sup_cfg = supervisor.agent_runtime.agent_config
    archive_info = archive_candidate_snapshot(workflow, item, reason="supervisor_review")

    if approved:
        baseline_dir = (
            workflow.baseline_workspace_path() if clean_cid != BASELINE_ID else None
        )
        pf = await preflight_workflow_directory(
            item.code_workspace_path,
            baseline_dir=str(baseline_dir) if baseline_dir is not None else None,
            replay_session_path=workflow.checkpoint.active_inner_session,
            caller=supervisor,
        )
        if not pf.get("ok"):
            issues = "; ".join(str(x) for x in pf.get("issues", ()))  # type: ignore[arg-type]
            raise ToolError(
                f"Cannot approve #{clean_cid}; deterministic preflight failed: {issues}"
            )
        review_note = (
            f"\n## Supervisor Pre-Cut-In Review (APPROVED)\n\n{summary.strip()}\n"
        )
        workflow.exploration_pool.update(
            clean_cid,
            status="approved",
            checker_name=supervisor.agent_name,
            checker_model=sup_cfg.model,
            record_entry=review_note,
        )
        matched_order = workflow.find_order_for_candidate(clean_cid)
        if matched_order is not None:
            workflow.update_design_order(
                matched_order.order_id,
                status="approved",
                review_summary=summary.strip(),
            )
        workflow.save_checkpoint()
        return {
            "candidate_id": clean_cid,
            "status": "approved",
            "workspace_path": item.code_workspace_path,
            "compatible_switch_tiers": pf.get("compatible_switch_tiers", []),
            "archive": archive_info,
        }

    # `approved == False`: keep prior code in `archive/rev-<k>/` and route rework back to `Designer`.
    review_note = (
        f"\n## Supervisor Pre-Cut-In Review (REWORK REQUESTED)\n\n{summary.strip()}\n"
    )
    workflow.exploration_pool.update(
        clean_cid,
        status="exploring",
        checker_name=supervisor.agent_name,
        checker_model=sup_cfg.model,
        record_entry=review_note,
    )
    matched_order = workflow.find_order_for_candidate(clean_cid)
    if matched_order is not None:
        updated_order = workflow.update_design_order(
            matched_order.order_id,
            status="rework_requested",
            review_summary=summary.strip(),
        )
        order_id = updated_order.order_id
    else:
        workflow.checkpoint.order_sequence += 1
        order_id = f"D{workflow.checkpoint.order_sequence}"
        rework_order = DesignOrder(
            order_id=order_id,
            title=f"Rework #{clean_cid} ({item.name})",
            parent_exploration_ids=list(item.parent_exploration_ids),
            primary_evidence=f"Candidate #{clean_cid} at `{item.code_workspace_path}`.",
            upstream_root_cause="Pre-cut-in review findings requiring structural rework.",
            symmetric_paths=["Sweep all symmetric execution and resume paths"],
            acceptance_criteria=summary.strip(),
            status="rework_requested",
            candidate_id=clean_cid,
            review_summary=summary.strip(),
        )
        workflow.checkpoint.design_orders.append(rework_order)
    workflow.save_checkpoint()
    workflow.notify_designer_wake()
    return {
        "candidate_id": clean_cid,
        "status": "exploring",
        "order_id": order_id,
        "order_status": "rework_requested",
        "archive": archive_info,
    }


async def manage_inner_session(
    action: InnerSessionAction,
    session_name: RequiredText,
    workflow_spec: str | None = None,
    task_file: str | None = None,
    harness: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    references: list[str] | None = None,
    switch_tier: SwitchTier = "hot_switch",
    new_session_name: str | None = None,
    steer_target: str | None = None,
    steer_message: str | None = None,
    nudges: dict[str, str] | None = None,
    cancel_queued_experiments: dict[str, str] | None = None,
    requested_directions: list[str] | None = None,
    role_quotas: dict[str, int | str] | None = None,
    role_allocations: dict[str, list[dict[str, object]]] | None = None,
    experiment_resource_units: dict[str, str] | None = None,
    drain_active_experiments: bool = True,
    drain_timeout_seconds: float = DEFAULT_DRAIN_TIMEOUT_SECONDS,
    stop_previous: bool = True,
    seed_from_exploration_id: str | None = None,
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Execute any inner-workflow lifecycle operation owned by `Supervisor`.

    Actions:
    - `'status'`: read O(1) disk/telemetry snapshot of `session_name`.
    - `'start'`: launch a detached inner session (`forersi run --detach`, optional `references`).
    - `'steer'`: apply live runtime modifications (`role_quotas`, `role_allocations`,
      `experiment_resource_units`, `cancel_queued_experiments`) and/or agent & Watchdog reminders
      (`nudges`, `steer_target` + `steer_message`, `requested_directions`) with verified receipt.
    - `'hot_switch'`: hot-load `workflow_spec` onto `session_name` via `.workflow-switch` (archiving
      the inner session's previously active workflow directory under `runtime/workflow_archive/`).
    - `'resume'`: resume a paused inner session (`workflow_spec=None`), or drain active GPU leases
      and reload `session_name` onto `workflow_spec` via `forersi resume --detach --workflow <dir>`
      (archiving the prior inner workflow directory).
    - `'relaunch_with_reference'`: stop `session_name` (`stop_previous=True`) and launch
      `new_session_name` on `workflow_spec` with `--reference <session_name>`, carried `shared/` +
      `knowledge_base/` assets, and optional `seed_from_exploration_id`.
    - `'stop'`: stop `session_name` cleanly.

    Any candidate under `<outer-session>/workspaces/` must first be approved via
    `review_workflow_candidate(..., approved=True)` (or already `mature`).
    """
    workflow = supervisor.workflow
    clean_session = session_name.strip()
    matched_candidate: ExplorationItem | None = None
    if (
        action in ("start", "hot_switch", "resume", "relaunch_with_reference", "switch")
        and workflow_spec
        and workflow_spec.strip()
    ):
        matched_candidate = enforce_approved_candidate_gate(workflow, workflow_spec)

    resolved_task = (
        Path(task_file).expanduser().resolve() if task_file and task_file.strip() else None
    )
    baseline_dir = (
        workflow.baseline_workspace_path()
        if (matched_candidate is None or matched_candidate.exploration_id != BASELINE_ID)
        else None
    )
    try:
        result = await control_inner_session(
            action,
            session_name=clean_session,
            output_dir=workflow.session_directory.parent,
            cache_dir=workflow.cache_directory,
            outer_session_name=workflow.session_directory.name,
            outer_session_dir=workflow.session_directory,
            workflow_spec=workflow_spec,
            task_file=resolved_task,
            harness=harness,
            model=model,
            effort=effort,
            references=tuple(references or ()),
            switch_tier=switch_tier,
            new_session_name=new_session_name,
            baseline_dir=baseline_dir,
            steer_target=steer_target,
            steer_message=steer_message,
            nudges=nudges,
            cancel_queued_experiments=cancel_queued_experiments,
            requested_directions=requested_directions,
            role_quotas=role_quotas,
            role_allocations=role_allocations,
            experiment_resource_units=experiment_resource_units,
            drain_active_experiments=drain_active_experiments,
            drain_timeout_seconds=drain_timeout_seconds,
            stop_previous=stop_previous,
            seed_from_exploration_id=seed_from_exploration_id,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise ToolError(str(error)) from error

    recorded_dir = str(result.get("session_directory") or clean_session)
    target_ref = (
        recorded_dir
        if Path(clean_session).is_absolute() or len(Path(clean_session).parts) > 1
        else str(result.get("session_name") or clean_session)
    )
    resolved_action = str(result.get("action") or action)
    active_ref = target_ref
    if resolved_action == "relaunch_with_reference" and new_session_name and new_session_name.strip():
        active_ref = (
            recorded_dir
            if Path(new_session_name.strip()).is_absolute()
            or len(Path(new_session_name.strip()).parts) > 1
            else new_session_name.strip()
        )

    if resolved_action in ("start", "hot_switch", "resume", "relaunch_with_reference"):
        workflow.register_managed_inner_session(active_ref, make_active=True)
    elif resolved_action in ("status", "steer") and workflow.checkpoint.active_inner_session is None:
        snap = result.get("snapshot") if isinstance(result.get("snapshot"), dict) else result
        if isinstance(snap, dict) and bool(snap.get("exists")):
            workflow.bind_active_inner_session(target_ref)

    if (
        matched_candidate is not None
        and matched_candidate.exploration_id is not None
        and resolved_action in ("start", "hot_switch", "resume", "relaunch_with_reference")
    ):
        cid = matched_candidate.exploration_id
        sup_cfg = supervisor.agent_runtime.agent_config
        if matched_candidate.status != "mature":
            workflow.checkpoint.observing_candidate_id = cid
        if matched_candidate.status == "approved":
            workflow.exploration_pool.update(
                cid,
                status="experimenting",
                experimenter_name=supervisor.agent_name,
                experimenter_model=sup_cfg.model,
                experiment_summary=f"Activated on inner session `{active_ref}` via `{resolved_action}`.",
                record_entry=(
                    f"\n## Supervisor Inner Deployment (`{resolved_action}`)\n\n"
                    f"Activated on `{active_ref}`: `{json.dumps(result, ensure_ascii=False)}`\n"
                ),
            )

    workflow.save_checkpoint()
    return result


async def submit_supervision_turn(
    report_path: RequiredText,
    action: SupervisionAction,
    next_check_after_seconds: int = 300,
    wake_after_inner_events: int = 1,
    active_inner_session: str | None = None,
    candidate_id: str | None = None,
    settlement: CandidateSettlement | None = None,
    analysis_summary: str | None = None,
    experiment_summary: str | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    confirmed_stop_condition: str | None = None,
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Publish this turn's Markdown supervision report and commit the next supervision decision.

    First complete any candidate reviews (`review_workflow_candidate`) and inner runtime operations
    (`manage_inner_session`), write your supervision report to the assigned `review_path`
    (`report_path`), and then choose `action`:
    - `'observe'`: continue zero-LLM reactive monitoring (`next_check_after_seconds >= 10`), waking
      immediately on inner-session transitions or `Designer` candidate submissions.
    - `'settle_candidate'`: settle `candidate_id` as `settlement='mature'` (after verifying
      post-switch inner `workflow_cohorts`, primary trajectories, and symmetric paths) or
      `settlement='retired'` (archiving prior code and diff before reclaiming its workspace).
    - `'finish_evolution'`: conclude the evolution session once at least one `Designer`-authored or
      refined workflow directory has been empirically verified as `'mature'`.
    """
    supervisor.require_tool_submission(submit_supervision_turn.__name__)
    workflow = supervisor.workflow
    if workflow.exploration_pool.is_empty() and not workflow.has_active_design_orders():
        raise ToolError(
            "Before ending bootstrap, either snapshot an existing starting workflow via "
            "`register_baseline_workflow` or dispatch an initial cold-start design order "
            "(`parent_exploration_ids=[]`) to `Designer` via `dispatch_design_order`."
        )
    if isinstance(next_check_after_seconds, bool) or next_check_after_seconds < 10:
        raise ToolError("`next_check_after_seconds` must be an integer >= 10 seconds.")
    if isinstance(wake_after_inner_events, bool) or wake_after_inner_events < 1:
        raise ToolError("`wake_after_inner_events` must be an integer >= 1.")

    clean_inner = (
        active_inner_session.strip()
        if active_inner_session and active_inner_session.strip()
        else workflow.checkpoint.active_inner_session
    )
    clean_cid = candidate_id.strip() if candidate_id and candidate_id.strip() else None

    unreviewed_from_turn_start = [
        cid
        for cid in supervisor.turn_initial_pending_reviews
        if cid != clean_cid
        and (cand := find_pool_item(workflow, cid)) is not None
        and cand.status == "pending_confirmation"
    ]
    if unreviewed_from_turn_start:
        pending_txt = ", ".join(f"#{cid}" for cid in unreviewed_from_turn_start)
        raise ToolError(
            f"Candidate {pending_txt} is awaiting your review (`status='pending_confirmation'`); "
            "call `review_workflow_candidate` (or retire it via `settle_candidate`) before ending "
            "this supervision turn."
        )

    clean_stop = (
        confirmed_stop_condition.strip()
        if confirmed_stop_condition and confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if action == "observe" or (action == "settle_candidate" and settlement != "mature"):
            raise ToolError(
                "`confirmed_stop_condition` may only be set when promoting a candidate to "
                "`mature` or calling `finish_evolution`."
            )
        revision = workflow.task.current_task
        declared = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop not in declared:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop!r} does not match any declared "
                f"`constraints.stop_conditions`: {list(declared)}."
            )

    if action == "settle_candidate":
        if not clean_cid:
            raise ToolError("`settle_candidate` requires `candidate_id`.")
        item = require_candidate_item(workflow, clean_cid)
        if item.status in ("mature", "retired"):
            raise ToolError(f"Candidate #{clean_cid} is already finalized ({item.status}).")
        if settlement not in ("mature", "retired"):
            raise ToolError("`settle_candidate` requires `settlement` ('mature' or 'retired').")
        if clean_cid == BASELINE_ID and settlement == "retired":
            raise ToolError(
                "Cold-start baseline `#0` cannot be retired; request rework via "
                "`review_workflow_candidate(candidate_id='0', approved=False, ...)` before launch, "
                "or settle `#0`'s measured baseline as `'mature'` and branch `#1` from `#0`."
            )
        if settlement == "mature" and item.status not in ("approved", "experimenting"):
            raise ToolError(
                f"Candidate #{clean_cid} has status={item.status!r}; approve it first with "
                "`review_workflow_candidate(..., approved=True)` before promoting to `mature`."
            )
        if not analysis_summary or not analysis_summary.strip():
            raise ToolError("`settle_candidate` requires a non-empty `analysis_summary`.")
        if settlement == "mature" and item.code_workspace_path:
            base_dir = (
                workflow.baseline_workspace_path() if clean_cid != BASELINE_ID else None
            )
            pf = await preflight_workflow_directory(
                item.code_workspace_path,
                baseline_dir=str(base_dir) if base_dir is not None else None,
                replay_session_path=clean_inner,
                caller=supervisor,
            )
            if not pf.get("ok"):
                issues = "; ".join(str(x) for x in pf.get("issues", ()))  # type: ignore[arg-type]
                raise ToolError(
                    f"Cannot promote #{clean_cid} to `mature`; preflight failed: {issues}"
                )

    elif action == "finish_evolution":
        pool_items = workflow.exploration_pool.list()
        pending_any = [
            it.exploration_id for it in pool_items if it.status == "pending_confirmation"
        ]
        if pending_any:
            raise ToolError(
                f"Review pending candidate(s) {pending_any} before calling `finish_evolution`."
            )
        verified_designer_mature = [
            it
            for it in pool_items
            if it.status == "mature"
            and (
                it.exploration_id != BASELINE_ID
                or it.workgroup_name == DESIGNERS_WORKGROUP_NAME
            )
        ]
        if not verified_designer_mature:
            raise ToolError(
                "Promote at least one `Designer`-built workflow directory to `mature` via "
                "`settle_candidate` before calling `finish_evolution`."
            )

    try:
        published_path = supervisor.reports.publish(Path(report_path), supervisor.review_path)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error

    supervisor.last_decision = SupervisionTurnDecision(
        action=action,
        report_path=published_path,
        next_check_after_seconds=int(next_check_after_seconds),
        wake_after_inner_events=int(wake_after_inner_events),
        active_inner_session=clean_inner,
        candidate_id=clean_cid,
        settlement=settlement,
        analysis_summary=analysis_summary.strip() if analysis_summary else None,
        experiment_summary=experiment_summary.strip() if experiment_summary else None,
        measurements=tuple(measurements or ()),
        confirmed_stop_condition=clean_stop,
    )
    return {
        "published_report": str(published_path),
        "action": action,
        "candidate_id": clean_cid,
    }


# ------------------------------------------------------------------
# Designer MCP tools (cold-start v1 + iterative candidate authoring & archival submission)
# ------------------------------------------------------------------


async def prepare_workflow_candidate(
    parent_exploration_ids: list[str],
    name: RequiredText,
    description: RequiredText,
    record_markdown: RequiredText,
    workflow_slug: str | None = None,
    starter_kind: StarterWorkflowKind = "default_subclass",
    target_metrics: list[MetricTarget] | None = None,
    *,
    designer: "DesignerAgent",
) -> dict[str, object]:
    """Allocate an isolated candidate workflow directory `<session>/workspaces/<id>-<name>/`.

    Supports two modes:
    1. Cold-start `v1` (`parent_exploration_ids=[]` when `ExplorationPool` is empty): allocates `#0`
       (`workspaces/0-<name>/`) seeded with either `starter_kind='default_subclass'` (incremental
       `DefaultWorkflow` pool customization) or `starter_kind='custom_base'` (clean `BaseWorkflow` +
       `BaseAgent` topology for non-pool patterns such as self-play or adversarial co-evolution).
    2. Iterative refinement (`parent_exploration_ids=['0', ...]`): copies the primary parent
       (`parent_exploration_ids[0]`) cleanly into `workspaces/<id>-<name>/` without ever mutating
       `#0` or prior `mature` snapshots. Keep `name <= 28` display cells.
    """
    workflow = designer.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot prepare a candidate before a task revision is active.")

    if designer.active_candidate_id is not None:
        existing = require_candidate_item(workflow, designer.active_candidate_id)
        if existing.status in ("exploring", "pending_confirmation") and existing.code_workspace_path:
            raise ToolError(
                f"Active design order already owns candidate #{existing.exploration_id} at "
                f"{existing.code_workspace_path}. Edit that directory in place and submit it via "
                f"`submit_workflow_candidate(candidate_id={existing.exploration_id!r}, ...)` "
                "(prior revisions are automatically archived in `explorations/<id>/archive/`)."
            )

    clean_parents = [p.strip() for p in parent_exploration_ids if p and p.strip()]
    is_cold_start = workflow.exploration_pool.is_empty()
    primary_parent: ExplorationItem | None = None
    if is_cold_start:
        if clean_parents:
            raise ToolError(
                "ExplorationPool is empty (cold-start `v1`): pass `parent_exploration_ids=[]` to "
                "create initial workflow `#0`."
            )
    else:
        if not clean_parents:
            raise ToolError(
                "`parent_exploration_ids` must reference at least one registered parent node "
                "(for example `['0']`)."
            )
        parents = [require_candidate_item(workflow, pid) for pid in clean_parents]
        primary_parent = parents[0]
        if (
            not primary_parent.code_workspace_path
            or not Path(primary_parent.code_workspace_path).is_dir()
        ):
            raise ToolError(
                f"Primary parent #{primary_parent.exploration_id} has no workflow directory on disk."
            )

    try:
        submission = ExplorationSubmission(
            name=name,
            description=description,
            parent_exploration_ids=clean_parents,
            target_metrics=list(target_metrics or ()),
        )
    except ValidationError as error:
        raise ToolError(f"Invalid candidate metadata: {error}") from error

    cfg = designer.agent_runtime.agent_config
    item = ExplorationItem(
        **submission.model_dump(),
        status="exploring",
        workgroup_name=designer.workgroup.workgroup_name,
        explorer_name=designer.agent_name,
        explorer_model=cfg.model,
        workflow_source="cold_start" if is_cold_start else workflow.active_workflow_source(),
    )
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    cid = workflow.exploration_pool.add(
        item,
        task_revision_number=revision.revision_number,
        record_entry=record_markdown,
        workspace_root=workflow.workspaces_directory,
    )
    assert item.code_workspace_path is not None
    candidate_dir = Path(item.code_workspace_path).resolve()
    if primary_parent is not None and primary_parent.code_workspace_path:
        copy_workflow_tree(Path(primary_parent.code_workspace_path).resolve(), candidate_dir)
    else:
        slug = sanitize_archive_slug(workflow_slug or name)
        materialize_starter_workflow(
            candidate_dir,
            workflow_slug=slug,
            starter_kind=starter_kind,
        )

    record_path = (
        workflow.exploration_pool.item_directory(cid, item.name) / item.exploration_record_path
    ).resolve()
    designer.active_candidate_id = cid
    if designer.active_order_id is not None:
        workflow.bind_order_candidate(designer.active_order_id, cid)
    workflow.publish_agent_states()
    workflow.save_checkpoint()
    return {
        "exploration_id": cid,
        "cold_start_initial_workflow": is_cold_start,
        "workspace_path": str(candidate_dir),
        "record_path": str(record_path),
    }


async def submit_workflow_candidate(
    candidate_id: RequiredText,
    summary: RequiredText,
    forward_deduction: RequiredText,
    record_markdown: RequiredText | None = None,
    recommended_switch_tier: EvolutionSwitchMode = "hot_switch",
    updated_profile_markdown: str | None = None,
    *,
    designer: "DesignerAgent",
) -> dict[str, object]:
    """Preflight, archive (`archive/rev-<k>/` + `workspace.patch`), and submit `candidate_id` to `Supervisor`.

    Runs `<5s` `preflight_workflow_directory` (`ruff`, `.j2` block validation, `StrictUndefined`
    rendering, `WorkflowOverlay` smoke, and historical-node validation replay), snapshots the full
    submitted revision under `explorations/<id>-<name>/archive/rev-<k>/` (preserving prior `rev-1..k-1`
    code across every rework or modification), writes exact unified diffs, and wakes `Supervisor`
    for pre-cut-in review. When creating cold-start `#0` (`shared/workflow_profile.md` does not yet
    exist), pass `updated_profile_markdown` to establish the workflow profile index.
    """
    designer.require_tool_submission(submit_workflow_candidate.__name__)
    workflow = designer.workflow
    clean_cid = candidate_id.strip()
    if designer.active_candidate_id is not None and clean_cid != designer.active_candidate_id:
        raise ToolError(
            f"Active design order is bound to candidate #{designer.active_candidate_id}, "
            f"not #{clean_cid}."
        )
    item = require_candidate_item(workflow, clean_cid)
    if item.status in ("mature", "retired"):
        raise ToolError(f"Candidate #{clean_cid} is already finalized ({item.status}).")
    if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
        raise ToolError(f"Candidate #{clean_cid} has no workflow directory on disk.")

    if not workflow.profile_path.is_file() and not (
        updated_profile_markdown and updated_profile_markdown.strip()
    ):
        raise ToolError(
            "`shared/workflow_profile.md` does not exist yet (cold-start `#0`): pass a concise "
            "structural index and per-role expert benchmark in `updated_profile_markdown`."
        )

    baseline_dir = workflow.baseline_workspace_path() if clean_cid != BASELINE_ID else None
    pf = await preflight_workflow_directory(
        item.code_workspace_path,
        baseline_dir=str(baseline_dir) if baseline_dir is not None else None,
        replay_session_path=workflow.checkpoint.active_inner_session,
        caller=designer,
    )
    if not pf.get("ok"):
        issues = "; ".join(str(x) for x in pf.get("issues", ()))  # type: ignore[arg-type]
        raise ToolError(f"Candidate #{clean_cid} failed deterministic preflight: {issues}")

    if recommended_switch_tier != "offline_only":
        compatible = pf.get("compatible_switch_tiers", ())
        if isinstance(compatible, list) and recommended_switch_tier not in compatible:
            raise ToolError(
                f"Candidate #{clean_cid} is incompatible with recommended_switch_tier="
                f"{recommended_switch_tier!r} (compatible: {compatible})."
            )

    if updated_profile_markdown and updated_profile_markdown.strip():
        workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(workflow.profile_path, updated_profile_markdown.rstrip("\n") + "\n")

    archive_info = archive_candidate_snapshot(workflow, item, reason="designer_submission")

    entry_parts: list[str] = []
    if record_markdown and record_markdown.strip():
        entry_parts.append(record_markdown.strip())
    rev_num = archive_info.get("revision")
    archive_dir = archive_info.get("archive_dir")
    patch_file = archive_info.get("workspace_patch")
    entry_parts.append(
        f"## Designer Revision Submission (rev-{rev_num}, `{recommended_switch_tier}`)\n\n"
        f"- Summary: {summary.strip()}\n"
        f"- Forward causal & throughput deduction: {forward_deduction.strip()}\n"
        f"- Archived snapshot: `{archive_dir}`\n"
        f"- Unified diff: `{patch_file}`\n"
    )
    workflow.exploration_pool.update(
        clean_cid,
        status="pending_confirmation",
        record_entry="\n\n" + "\n\n".join(entry_parts) + "\n",
    )
    designer.active_candidate_id = clean_cid
    designer.last_submission = DesignerSubmission(
        candidate_id=clean_cid,
        summary=summary.strip(),
        forward_deduction=forward_deduction.strip(),
        recommended_switch_tier=recommended_switch_tier,
        preflight=pf,
        archive=archive_info,
    )
    workflow.save_checkpoint()
    return {
        "candidate_id": clean_cid,
        "status": "pending_confirmation",
        "revision": rev_num,
        "archive_dir": archive_dir,
        "workspace_patch": patch_file,
        "changed_files": archive_info.get("changed_files", []),
        "compatible_switch_tiers": pf.get("compatible_switch_tiers", []),
        "resident_prompt_delta_chars": pf.get("resident_prompt_delta_chars"),
    }


# ------------------------------------------------------------------
# Candidate lookup, pre-cut-in gate, and archival helpers
# ------------------------------------------------------------------


def find_pool_item(
    workflow: "DefaultMetaWorkflow",
    candidate_id: str,
) -> ExplorationItem | None:
    """Return `candidate_id` from `ExplorationPool`, or `None` when absent."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError:
        return None


def require_candidate_item(
    workflow: "DefaultMetaWorkflow",
    candidate_id: str,
) -> ExplorationItem:
    """Fetch `candidate_id` from `ExplorationPool` or raise an actionable `ToolError`."""
    item = find_pool_item(workflow, candidate_id)
    if item is None:
        raise ToolError(f"Candidate #{candidate_id} does not exist in ExplorationPool.")
    return item


def resolve_parent_workspace_path(
    workflow: "DefaultMetaWorkflow",
    item: ExplorationItem,
) -> Path | None:
    """Resolve `item`'s primary parent workflow directory on disk (or `#0` / `None` for cold-start `#0`)."""
    for pid in item.parent_exploration_ids:
        parent = find_pool_item(workflow, pid)
        if (
            parent is not None
            and parent.code_workspace_path
            and Path(parent.code_workspace_path).is_dir()
        ):
            return Path(parent.code_workspace_path).resolve()
        if parent is not None and parent.exploration_id is not None:
            parent_item_dir = workflow.exploration_pool.item_directory(
                parent.exploration_id, parent.name
            )
            parent_archive = parent_item_dir / "archive"
            if parent_archive.is_dir():
                revs = sorted(
                    d for d in parent_archive.iterdir() if d.is_dir() and d.name.startswith("rev-")
                )
                if revs:
                    return revs[-1].resolve()
    if item.exploration_id != BASELINE_ID:
        return workflow.baseline_workspace_path()
    return None


def archive_candidate_snapshot(
    workflow: "DefaultMetaWorkflow",
    item: ExplorationItem,
    *,
    reason: str,
) -> dict[str, object]:
    """Archive `item`'s current workflow directory into `explorations/<id>-<name>/archive/rev-<k>/`."""
    if not item.exploration_id or not item.code_workspace_path:
        return {}
    cand_dir = Path(item.code_workspace_path)
    if not cand_dir.is_dir():
        return {}
    item_dir = workflow.exploration_pool.item_directory(item.exploration_id, item.name)
    parent_dir = resolve_parent_workspace_path(workflow, item)
    return archive_workflow_revision(
        item_dir,
        cand_dir,
        parent_dir=parent_dir,
        reason=reason,
    )


def enforce_approved_candidate_gate(
    workflow: "DefaultMetaWorkflow",
    workflow_spec: str,
) -> ExplorationItem | None:
    """Block `manage_inner_session` from deploying unapproved `<session>/workspaces/<id>` candidates."""
    raw = Path(workflow_spec.strip()).expanduser()
    resolved = (
        (workflow.session_directory / raw).resolve()
        if not raw.is_absolute() and (workflow.session_directory / raw).exists()
        else raw.resolve()
    )
    ws_root = workflow.workspaces_directory.resolve()
    if not resolved.is_relative_to(ws_root):
        return None
    for item in workflow.exploration_pool.list():
        if not item.code_workspace_path:
            continue
        item_path = Path(item.code_workspace_path).resolve()
        if resolved == item_path or resolved.is_relative_to(item_path):
            if item.status in ("approved", "experimenting", "mature"):
                return item
            raise ToolError(
                f"Candidate #{item.exploration_id} ({item.name}) has status={item.status!r} and has not "
                "passed `Supervisor` pre-cut-in review yet; call "
                f"`review_workflow_candidate(candidate_id={item.exploration_id!r}, approved=True, ...)` first."
            )
    return None
