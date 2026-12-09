# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional MCP tools for `SupervisorAgent` (baseline registration, orders, review, settlement).

Inner-session lifecycle operations (`forersi run --detach`, `forersi stop`,
`forersi resume --detach --workflow <dir>`, and `runtime/.workflow-switch`) and primary
file/transcript reads execute directly via native shell and file tools rather than MCP wrappers.
"""

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.experiment_report import (
    ExperimentMetricResult,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.loader import BUILTIN_WORKFLOWS, load_workflow_class
from forersi.workflow_runtimes.types import RequiredText

from ...archival import (
    archive_candidate_snapshot,
    archive_workflow_revision,
    copy_workflow_tree,
    find_pool_item,
    materialize_starter_workflow,
    require_candidate_item,
)
from ...checkpoint import (
    DESIGNERS_WORKGROUP_NAME,
    DesignOrder,
    RsiSwitchMode,
)
from ...preflight import preflight_workflow_directory

if TYPE_CHECKING:
    from .agent import SupervisorAgent

__all__ = [
    "CandidateSettlement",
    "SupervisionAction",
    "SupervisionTurnDecision",
    "cancel_design_order",
    "dispatch_design_order",
    "register_baseline_workflow",
    "review_workflow_candidate",
    "submit_supervision_turn",
]

type SupervisionAction = Literal[
    "observe",
    "settle_candidate",
    "finish",
]
type CandidateSettlement = Literal["mature", "retired"]


@dataclass(frozen=True, slots=True)
class SupervisionTurnDecision:
    """Validated turn decision submitted by `Supervisor` via `submit_supervision_turn`."""

    action: SupervisionAction
    report_path: Path
    next_check_after_seconds: int = 600
    wake_after_inner_events: int = 1
    active_inner_session: str | None = None
    observing_candidate_id: str | None = None
    candidate_id: str | None = None
    settlement: CandidateSettlement | None = None
    analysis_summary: str | None = None
    experiment_summary: str | None = None
    measurements: tuple[ExperimentMetricResult, ...] = ()
    confirmed_stop_condition: str | None = None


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
    path, `'inference'`, `'default'`, or `'rsi-default'`). When NO initial workflow exists yet (cold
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
                "(pass an existing directory path, 'inference', 'default', or 'rsi-default', or use "
                "`dispatch_design_order(parent_exploration_ids=[], ...)` for cold-start creation)."
            )
        source_dir = candidate_src

    if target_inner_session and target_inner_session.strip():
        workflow.bind_active_inner_session(target_inner_session.strip())
        workflow.record_candidate_inner_session(
            BASELINE_ID,
            target_inner_session.strip(),
            register_managed=True,
        )
    for ref in workflow.reference_sessions:
        workflow.record_candidate_inner_session(BASELINE_ID, ref.name)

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
        materialize_starter_workflow(snapshot_dir, workflow_slug="custom-default")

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
    recommended_switch_tier: RsiSwitchMode = "hot_switch",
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
    - `approved=True`: marks `#ID` `'approved'` so `Supervisor` can deploy `<workspace_path>` to the
      inner session directly via Bash (`forersi run --detach`, `runtime/.workflow-switch`, or
      `forersi resume --detach --workflow <dir>`) and pass `observing_candidate_id` in
      `submit_supervision_turn`.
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
        clear_consumed_candidate_wake(workflow)
        workflow.save_checkpoint()
        return {
            "candidate_id": clean_cid,
            "status": "approved",
            "workspace_path": item.code_workspace_path,
            "compatible_switch_tiers": pf.get("compatible_switch_tiers", []),
            "archive": archive_info,
        }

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
    clear_consumed_candidate_wake(workflow)
    workflow.save_checkpoint()
    workflow.notify_designer_wake()
    return {
        "candidate_id": clean_cid,
        "status": "exploring",
        "order_id": order_id,
        "order_status": "rework_requested",
        "archive": archive_info,
    }


async def submit_supervision_turn(
    report_path: RequiredText,
    action: SupervisionAction,
    next_check_after_seconds: int = 600,
    wake_after_inner_events: int = 1,
    active_inner_session: str | None = None,
    observing_candidate_id: str | None = None,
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

    First complete any candidate reviews (`review_workflow_candidate`) and inner lifecycle shell
    operations (`forersi` CLI / `runtime/.workflow-switch`), write your supervision report to
    `review_path` (`report_path`), pass `active_inner_session` (and `observing_candidate_id` when
    a reviewed candidate has been deployed to that inner session), and choose `action`:
    - `'observe'`: continue zero-LLM reactive monitoring (`next_check_after_seconds >= 10`), waking
      immediately on inner-session transitions or `Designer` candidate submissions.
    - `'settle_candidate'`: settle `candidate_id` as `settlement='mature'` (after verifying
      post-switch inner `workflow_cohorts`, primary trajectories, and symmetric paths) or
      `settlement='retired'` (archiving prior code and diff before reclaiming its workspace).
    - `'finish'`: conclude the RSI workflow session once at least one `Designer`-authored or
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
    clean_obs = (
        observing_candidate_id.strip()
        if observing_candidate_id and observing_candidate_id.strip()
        else None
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

    if clean_obs is not None:
        obs_item = require_candidate_item(workflow, clean_obs)
        if obs_item.status not in ("approved", "experimenting", "mature"):
            raise ToolError(
                f"Candidate #{clean_obs} has status={obs_item.status!r}; approve it first via "
                "`review_workflow_candidate(..., approved=True)` before deploying or observing it."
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
                "`mature` or calling `finish`."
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

    elif action == "finish":
        pool_items = workflow.exploration_pool.list()
        pending_any = [
            it.exploration_id for it in pool_items if it.status == "pending_confirmation"
        ]
        if pending_any:
            raise ToolError(
                f"Review pending candidate(s) {pending_any} before calling `finish`."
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
                "`settle_candidate` before calling `finish`."
            )

    try:
        published_path = supervisor.reports.publish(Path(report_path), supervisor.review_path)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error

    if clean_obs is not None:
        obs_item = require_candidate_item(workflow, clean_obs)
        sup_cfg = supervisor.agent_runtime.agent_config
        if clean_inner:
            workflow.record_candidate_inner_session(
                clean_obs,
                clean_inner,
                register_managed=True,
            )
        if obs_item.status != "mature":
            workflow.checkpoint.observing_candidate_id = clean_obs
        if obs_item.status == "approved":
            workflow.exploration_pool.update(
                clean_obs,
                status="experimenting",
                experimenter_name=supervisor.agent_name,
                experimenter_model=sup_cfg.model,
                experiment_summary=f"Deployed onto inner session `{clean_inner or 'inner'}`.",
                record_entry=(
                    f"\n## Supervisor Inner Deployment\n\n"
                    f"Activated on inner session `{clean_inner or 'inner'}`.\n"
                ),
            )
    if action == "settle_candidate" and clean_cid and clean_inner:
        workflow.record_candidate_inner_session(
            clean_cid,
            clean_inner,
            register_managed=True,
        )

    supervisor.last_decision = SupervisionTurnDecision(
        action=action,
        report_path=published_path,
        next_check_after_seconds=int(next_check_after_seconds),
        wake_after_inner_events=int(wake_after_inner_events),
        active_inner_session=clean_inner,
        observing_candidate_id=clean_obs,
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


def clear_consumed_candidate_wake(workflow: object) -> None:
    """Clear any mid-turn `designer_candidate_submitted` wakeup once no pending reviews remain."""
    from ...workflow import DefaultRsiWorkflow

    if not isinstance(workflow, DefaultRsiWorkflow) or workflow.has_pending_candidate_reviews():
        return
    workflow.checkpoint.pending_wake_reasons = [
        reason
        for reason in workflow.checkpoint.pending_wake_reasons
        if reason != "designer_candidate_submitted"
    ]
    if not workflow.checkpoint.pending_wake_reasons and not workflow.shutting_down:
        workflow.operator_interrupt.clear()
