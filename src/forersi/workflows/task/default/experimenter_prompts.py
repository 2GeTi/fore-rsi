# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure stateless prompt context synthesis and rendering for `Experimenter` worker turns.

Owns zero mutable state. Precomputes comparable baseline and condition indexes once per
`ExplorationPool` snapshot so `RUN_EXPERIMENT` and `CHECK_EXPERIMENTS` turns render peer leases,
active runs, due runs, and queued candidate menus in a single pass without `O(Q * N)` rescans.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.evaluation.ladder import private_eval_directory_for_item
from forersi.workflow_runtimes.evaluation.metrics import format_declared_expected_vs_parents
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    map_superseded_parents,
    summarize_evaluation_turnaround_telemetry,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import operator_intent_file_path
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.standards import resolve_principle_paths

from .frontier_infra_audit import ARTIFACTS_DIR_NAME
from .lease_teardown import is_pid_alive

if TYPE_CHECKING:
    from .experimenter_agent import ExperimenterAgent
    from .experimenter_driver import ExperimentLeaseTable

__all__ = [
    "render_check_experiments_prompt",
    "render_experimenter_prompt",
    "render_run_experiment_prompt",
]

_QUEUE_TIER_LABELS: Mapping[int, str] = {
    0: "baseline",
    1: "screen_verified_full",
    2: "screen",
    3: "unscreened_full",
}


@dataclass(frozen=True, slots=True)
class _ExpectedMetricsContext:
    """Single-pass precomputed pool indexes shared across all entries in one prompt render."""

    items_by_id: dict[str, ExplorationItem]
    baselines_by_key: dict[Any, Any]
    known_ref_conditions: frozenset[str]
    known_valid_conditions: frozenset[str]


def _build_expected_metrics_context(
    pool_items: Sequence[ExplorationItem],
) -> _ExpectedMetricsContext:
    all_items = list(pool_items)
    items_by_id = {it.exploration_id: it for it in all_items if it.exploration_id is not None}
    base_idx, m_groups = group_measurements(all_items)
    baselines_by_key = {
        key: comparison_baseline(obs, base_idx)
        for key, obs in comparable_groups(all_items, m_groups).items()
    }
    known_ref = frozenset(
        m.condition.strip().lower()
        for it in all_items
        for m in it.measurements
        if m.status == "reference" and m.value is not None
    )
    known_valid = frozenset(
        m.condition.strip().lower()
        for it in all_items
        for m in it.measurements
        if m.status == "valid" and m.value is not None
    )
    return _ExpectedMetricsContext(
        items_by_id=items_by_id,
        baselines_by_key=baselines_by_key,
        known_ref_conditions=known_ref,
        known_valid_conditions=known_valid,
    )


def _build_item_entry(
    table: ExperimentLeaseTable,
    eid: str,
    *,
    metrics_ctx: _ExpectedMetricsContext,
) -> dict[str, Any]:
    item = table.workflow.exploration_pool.get(eid)
    item_dir = table.workflow.exploration_pool.item_directory(eid, item.name)
    lease = table.active_leases.get(eid)
    eval_mode = lease.evaluation_mode if lease is not None else table.queued_modes.get(eid, "full")
    prior_screen = table.has_prior_screen_evidence(item)
    tier_num = table.queue_priority_tier(eid, item, evaluation_mode=eval_mode)
    declared_summary = (
        ""
        if item.exploration_id == BASELINE_ID
        else format_declared_expected_vs_parents(
            item,
            metrics_ctx.items_by_id,
            metrics_ctx.baselines_by_key,
            evaluation_mode=eval_mode,
            known_ref_conditions=metrics_ctx.known_ref_conditions,
            known_valid_conditions=metrics_ctx.known_valid_conditions,
            max_targets=4,
        )
    )
    return {
        "exploration_id": eid,
        "name": item.name,
        "exploration_item": item,
        "item_directory": item_dir,
        "ancestor_ids": list(item.parent_exploration_ids),
        "code_workspace_path": item.code_workspace_path,
        "exploration_record_path": item_dir / item.exploration_record_path,
        "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
        "private_eval_directory": private_eval_directory_for_item(
            table.workflow.session_directory, eid
        ),
        "report_path": item_dir / EXPERIMENT_REPORT_FILENAME,
        "report_markdown_path": item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
        "leased_units": list(lease.units) if lease is not None else [],
        "units": list(lease.units) if lease is not None else [],
        "resource_grant": ", ".join(lease.units) if lease is not None else "menu_claim",
        "evaluation_mode": eval_mode,
        "execution_mode": lease.execution_mode if lease is not None else item.execution_mode,
        "topology_key": (
            lease.topology_key if lease is not None and lease.topology_key else item.topology_key
        )
        or "default",
        "expected_duration_seconds": item.expected_duration_seconds,
        "has_prior_screen_evidence": prior_screen,
        "queue_priority_tier": _QUEUE_TIER_LABELS.get(tier_num, "unscreened_full"),
        "declared_expected_summary": declared_summary,
        "explorer_model": item.explorer_model,
        "mechanism_family": item.mechanism_family,
        "resumed_interrupted": bool(lease and lease.interrupted),
        "interrupted": bool(lease and lease.interrupted),
        "interrupted_note": lease.note if (lease and lease.interrupted) else "",
        "cleanup_command": lease.cleanup_command if lease else "",
        "last_cleanup_status": lease.last_cleanup_status if lease else "",
        "elapsed_seconds": lease.elapsed_seconds() if lease is not None else 0,
        "pid": lease.pid if lease else None,
        "pid_running": is_pid_alive(lease.pid) if lease else False,
        "note": lease.note if lease else "",
        "experiment_commands": list(lease.experiment_commands) if lease else [],
        "estimated_seconds": lease.estimated_seconds if lease else None,
    }


def _build_queued_entries(
    table: ExperimentLeaseTable,
    queued_ids: Sequence[str],
    *,
    pool_items: Sequence[ExplorationItem],
    metrics_ctx: _ExpectedMetricsContext,
) -> list[dict[str, Any]]:
    if not queued_ids:
        return []
    superseded = map_superseded_parents(pool_items)
    return [
        {
            **_build_item_entry(table, eid, metrics_ctx=metrics_ctx),
            "superseded_parents": superseded.get(eid, ""),
        }
        for eid in queued_ids
    ]


def _common_measurement_context(
    table: ExperimentLeaseTable,
    agent: ExperimenterAgent,
    *,
    queued_experiments: Sequence[str],
    metrics_ctx: _ExpectedMetricsContext,
) -> dict[str, Any]:
    rec_batch, ready_peers, _ = table.recommended_batch_claim_limit(owner=agent.agent_name)
    return {
        "free_units": table.free_units(),
        "allocations": {
            eid: {"owner": lease.owner, "units": list(lease.units)}
            for eid, lease in table.active_leases.items()
        },
        "peer_active_experiments": [
            _build_item_entry(table, eid, metrics_ctx=metrics_ctx)
            for eid, lease in table.active_leases.items()
            if lease.owner and lease.owner != agent.agent_name
        ],
        "queued_experiments": list(queued_experiments),
        "recommended_batch_limit": rec_batch,
        "ready_peer_experimenter_groups": ready_peers,
        "comparison_catalog": table.workflow.comparison_catalog_summary(),
        "tool": "submit_experiment_report",
        "track_tool": "track_experiment",
        "claim_tool": "claim_experiment",
        "return_tool": "return_queued_experiment",
        "release_tool": "release_interrupted_lease",
    }


def render_run_experiment_prompt(
    table: ExperimentLeaseTable,
    agent: ExperimenterAgent,
    *,
    direct_id: str | None,
    menu_ids: Sequence[str],
) -> str:
    """Render `experimenter/run_experiment.j2` for a direct `#0` assignment or queued triage menu.

    Purpose:
        Build one `_ExpectedMetricsContext` per turn and render `common/user.j2` +
        `experimenter/run_experiment.j2` with peer runs, own active runs, and assigned/menu items.
    Callers:
        `ExperimenterWorkerPool._step_run_experiment`.
    Outputs & side effects:
        Returns rendered prompt text and increments `agent.dispatched_step_turns`.
    Failure & rollback invariants:
        Pure read-only over pool and lease state aside from `agent.dispatched_step_turns`.
    """
    pool_snapshot = table.workflow.exploration_pool.list()
    metrics_ctx = _build_expected_metrics_context(pool_snapshot)
    ctx = _common_measurement_context(
        table,
        agent,
        queued_experiments=menu_ids,
        metrics_ctx=metrics_ctx,
    )
    ctx["active_experiments"] = [
        _build_item_entry(table, eid, metrics_ctx=metrics_ctx)
        for eid, lease in table.active_leases.items()
        if lease.owner == agent.agent_name and eid != direct_id
    ]
    if direct_id is not None:
        ctx.update(
            menu_mode=False,
            assigned_entries=[_build_item_entry(table, direct_id, metrics_ctx=metrics_ctx)],
        )
    else:
        ctx.update(
            menu_mode=True,
            menu_entries=_build_queued_entries(
                table, menu_ids, pool_items=pool_snapshot, metrics_ctx=metrics_ctx
            ),
            assigned_entries=[],
        )
    return render_experimenter_prompt(
        table,
        agent,
        "experimenter/run_experiment.j2",
        ctx,
        exploration_id=direct_id,
        pool_items=pool_snapshot,
    )


def render_check_experiments_prompt(
    table: ExperimentLeaseTable,
    agent: ExperimenterAgent,
    *,
    due_ids: Sequence[str],
    live_owned_ids: Sequence[str],
    queued_menu_ids: Sequence[str],
) -> str:
    """Render `experimenter/check_experiments.j2` for due leases and optional same-turn claims.

    Purpose:
        Share one `_ExpectedMetricsContext` across due runs, other owned active runs, peer runs,
        and zero-gap same-turn queued entries.
    Callers:
        `ExperimenterWorkerPool._step_check_experiments`.
    Outputs & side effects:
        Returns rendered prompt text and increments `agent.dispatched_step_turns`.
    Failure & rollback invariants:
        Pure read-only over pool and lease state aside from `agent.dispatched_step_turns`.
    """
    pool_snapshot = table.workflow.exploration_pool.list()
    metrics_ctx = _build_expected_metrics_context(pool_snapshot)
    due_set = set(due_ids)
    ctx = _common_measurement_context(
        table,
        agent,
        queued_experiments=table.ordered_queued_ids(),
        metrics_ctx=metrics_ctx,
    )
    ctx.update(
        due_runs=[_build_item_entry(table, eid, metrics_ctx=metrics_ctx) for eid in due_ids],
        other_active_runs=[
            _build_item_entry(table, eid, metrics_ctx=metrics_ctx)
            for eid in live_owned_ids
            if eid not in due_set
        ],
        queued_entries=_build_queued_entries(
            table, queued_menu_ids, pool_items=pool_snapshot, metrics_ctx=metrics_ctx
        ),
    )
    return render_experimenter_prompt(
        table,
        agent,
        "experimenter/check_experiments.j2",
        ctx,
        pool_items=pool_snapshot,
    )


def render_experimenter_prompt(
    table: ExperimentLeaseTable,
    agent: ExperimenterAgent,
    template: str,
    context: Mapping[str, Any],
    *,
    exploration_id: str | None = None,
    pool_items: Sequence[ExplorationItem] | None = None,
) -> str:
    """Render `common/user.j2` + `template` plus live queue/lease dynamic sections for `agent`.

    Purpose:
        Combine seat knowledge/skill mounts, turnaround telemetry, principle re-anchor paths,
        live unit/queue/lease snapshot lines, and working-register reminders into one turn prompt.
    Callers:
        `render_run_experiment_prompt`, `render_check_experiments_prompt`, and
        `ExperimenterMaintenanceController`.
    Outputs & side effects:
        Returns rendered prompt text and increments `agent.dispatched_step_turns`.
    Failure & rollback invariants:
        Copies `context` before applying defaults so caller dicts remain unmodified.
    """
    workflow = table.workflow
    register_reanchor_due = agent.reanchor_due
    enriched: dict[str, Any] = dict(context)
    enriched.setdefault("member_specialty", agent.specialty)
    enriched.setdefault("mounted_skills", agent.mounted_skills())
    for kb_key, kb_val in agent.seat_prompt_knowledge_context(workflow.knowledge_store).items():
        enriched.setdefault(kb_key, kb_val)
    enriched.setdefault("compaction_reanchor_due", agent.compaction_reanchor_due)
    enriched.setdefault(
        "principle_reanchor_paths",
        [
            str(operator_intent_file_path(workflow.session_directory)),
            *(str(p) for p in resolve_principle_paths(("eval", "oversight", "code_style"))),
        ],
    )
    pool_items_now = (
        list(pool_items) if pool_items is not None else workflow.exploration_pool.list()
    )
    enriched.setdefault(
        "eval_turnaround_summary",
        summarize_evaluation_turnaround_telemetry(pool_items_now),
    )
    agent.dispatched_step_turns += 1
    user_hdr = workflow.render_role_prompt(
        "common/user.j2",
        {
            "viewer_workgroup": agent.workgroup.workgroup_name,
            "viewer_member": agent.get_full_name(),
        },
        exploration_id=exploration_id,
    )
    body = workflow.render_role_prompt(template, enriched, exploration_id=exploration_id)
    merged = merge_prompts([user_hdr, body])
    own_leases = [
        f"- Lease `#{lid}`: units={list(lease.units)}, mode=`{lease.evaluation_mode}`"
        f"{f', execution_mode=`{lease.execution_mode}`' if lease.execution_mode else ''}, "
        f"estimated={lease.estimated_seconds}s, "
        f"pid={lease.pid} ({'running' if is_pid_alive(lease.pid) else 'not running'})"
        for lid, lease in sorted(table.active_leases.items())
        if lease.owner == agent.agent_name or not lease.owner
    ]
    queued_now = table.ordered_queued_ids()
    free_now = table.free_units()
    queue_lines = [
        f"- Queued ({len(queued_now)}): "
        + (
            ", ".join(f"`#{qid}` ({table.queued_modes.get(qid, 'full')})" for qid in queued_now[:8])
            or "empty"
        ),
        f"- Free evaluation units ({len(free_now)}/{len(table.resource_units)}): "
        + (", ".join(f"`{uid}`" for uid in free_now[:8]) or "none"),
        f"- Shared runbook: `{workflow.runbook_path}` "
        f"({'ready' if workflow.runbook_path.is_file() else 'pending'})",
    ]
    dyn_sections: list[tuple[str, Sequence[str]]] = [
        ("Evaluation Queue, Units & Active Leases", (*queue_lines, *own_leases)),
    ]
    return append_working_register_reminder(
        merged,
        workflow.session_directory,
        active_step=agent.active_step_name or template,
        active_member=agent.get_full_name(),
        compaction_events=agent.observed_compaction_events,
        compaction_reanchor_due=register_reanchor_due,
        dynamic_sections=dyn_sections,
        default_topics=("eval", "oversight", "code_style"),
        items=pool_items_now,
    )
