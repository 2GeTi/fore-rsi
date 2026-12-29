# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only Explorer step prompt assembly, anti-poisoning anchor selection, and Turn-1 briefings.

Owns zero workflow state: projects `ExplorationPool`, `SharedCache`, and peer `ExplorerSlot`
views into small-step prompts and deposioned/failover briefings while offloading filesystem scans
and network reachability probes off the asyncio event loop:

    build_slot_step_prompt()
        --> asyncio.to_thread(probe_network_reachability / SharedCache inventory / pacing)
        --> _render_slot_step_body() (common/user.j2 + EXPLORER_STATE_GRAPH step template)
        --> asyncio.to_thread(append_working_register_reminder)
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.evaluation.metrics import (
    format_node_expectation_reconciliation,
    format_recorded_measurement_comparisons,
)
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
    compute_settled_since_primary_advance,
    find_unabsorbed_adoptable_nodes,
    format_synthesis_cadence_summary,
    summarize_evaluation_turnaround_telemetry,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_reference_landmarks,
    resolve_effective_time_budget,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    DeadEndAutopsy,
    Turn1Briefing,
    VerifiedFact,
    collect_recent_dead_end_autopsies,
)
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    extract_target_profile_top_bottleneck,
    list_cached_corpus_entries,
    list_cached_literature_stubs,
    probe_network_reachability,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    ProportionalPacingSnapshot,
    compute_proportional_pacing,
    resolve_session_proportional_pacing,
)
from forersi.workflow_runtimes.monitoring.frontier_ledger import extract_dead_end_triples
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    summarize_full_evaluation_durations,
)
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.workspaces.change_summary import collect_workspace_numstat_lines
from forersi.workflow_runtimes.workspaces.provisioning import is_populated_checkout_directory
from forersi.workflow_runtimes.workspaces.reclamation import resolve_parent_checkout_source

from .reference_adoption import is_uncalibrated_shell_target_profile
from .state_machine import EXPLORER_STATE_GRAPH, ExplorerSlot, ExplorerStep

if TYPE_CHECKING:
    from .explorer_agent import ExplorerAgent
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ARTIFACTS_DIR_NAME",
    "SharedCacheInventory",
    "build_quota_failover_briefing",
    "build_slot_depoisoned_briefing",
    "build_slot_step_prompt",
    "select_starting_anchor_entries",
]

ARTIFACTS_DIR_NAME = "artifacts"


@dataclass(frozen=True, slots=True)
class SharedCacheInventory:
    """Read-only snapshot of current `SharedCache` literature, stub, and cloned repository names."""

    cached_literature_names: tuple[str, ...] = ()
    cached_literature_stub_names: tuple[str, ...] = ()
    cached_repo_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _RenderedStepPrompt:
    """Intermediate prompt body plus live slot metadata passed into working-register injection."""

    merged_prompt: str
    slot_rows: tuple[str, ...]
    active_workspace: Path | None
    register_reanchor_due: bool


async def build_slot_step_prompt(
    workflow: TaskDefaultWorkflow,
    slot: ExplorerSlot,
    agent: ExplorerAgent,
    *,
    template: str,
    slots: Sequence[ExplorerSlot],
    primary_study_owner_slot: int | None,
    pool_items_all: list[ExplorationItem],
) -> str:
    """Assemble the active Explorer step prompt while offloading disk scans and probes off-loop.

    Called by `ExplorerPoolDriver.run_slot_loop` after `SELECT_DIRECTION` scratch workspace
    provisioning has settled. Returns the merged prompt string with working-register reminders.
    Mutates only `workflow.checkpoint.network_reachability` (cached probe), `agent.dispatched_step_turns`,
    and `#0`'s `baseline_measured_profile_sha256` digest on first `CONCLUDE_EXPLORATION`.
    """
    if not workflow.checkpoint.network_reachability and slot.state in (
        ExplorerStep.STUDY_PRIMARY,
        ExplorerStep.SELECT_DIRECTION,
        ExplorerStep.IMPLEMENT_AND_PROBE,
        ExplorerStep.CONCLUDE_EXPLORATION,
    ):
        workflow.checkpoint.network_reachability = await asyncio.to_thread(
            probe_network_reachability
        )

    shared_cache_inventory: SharedCacheInventory | None = None
    if slot.state in (ExplorerStep.SELECT_DIRECTION, ExplorerStep.IMPLEMENT_AND_PROBE):
        shared_cache_inventory = await asyncio.to_thread(
            _inspect_shared_cache_inventory,
            workflow,
        )

    probe_pacing: ProportionalPacingSnapshot | None = None
    if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE and slot.active_item_id != BASELINE_ID:
        elapsed_now = workflow.task.elapsed_seconds
        full_node_p50, _ = summarize_full_evaluation_durations(
            pool_items_all,
            active_seconds=elapsed_now,
        )
        eval_durs = sorted(
            float(it.total_experiment_seconds())
            for it in pool_items_all
            if it.reused_from is None and it.total_experiment_seconds() > 0
        )
        eval_p50 = eval_durs[len(eval_durs) // 2] if eval_durs else None
        probe_pacing = await asyncio.to_thread(
            resolve_session_proportional_pacing,
            workflow.session_directory,
            usage=workflow.cached_usage_summary,
            active_seconds=elapsed_now,
            eval_duration_p50_seconds=eval_p50,
            node_duration_p50_seconds=full_node_p50,
        )

    effective_template = EXPLORER_STATE_GRAPH.get(slot.state).template or template
    rendered = _render_slot_step_body(
        workflow,
        slot,
        agent,
        template=effective_template,
        slots=slots,
        primary_study_owner_slot=primary_study_owner_slot,
        pool_items_all=pool_items_all,
        probe_pacing=probe_pacing,
        shared_cache_inventory=shared_cache_inventory,
    )
    return await asyncio.to_thread(
        append_working_register_reminder,
        rendered.merged_prompt,
        workflow.session_directory,
        active_step=str(slot.state),
        active_member=agent.get_full_name(),
        compaction_events=agent.observed_compaction_events,
        compaction_reanchor_due=rendered.register_reanchor_due,
        dynamic_sections=(("Active Explorer Slot State & Invariants", rendered.slot_rows),),
        active_workspace=rendered.active_workspace,
        default_topics=("eval", "oversight", "code_style"),
        items=tuple(pool_items_all),
    )


def build_slot_depoisoned_briefing(
    workflow: TaskDefaultWorkflow,
    *,
    reason: str,
    latest_autopsy: DeadEndAutopsy | None = None,
    latest_candidate_key: tuple[str, str] | None = None,
) -> Turn1Briefing:
    """Synthesize a four-section Option-A `Turn1Briefing` grounded in Stigmergy disk pointers.

    Called by `ExplorerBlindCheckRunner` when blind `Checker` rejects a `#1+` candidate
    directionally, by parity, or for bloat so the cleanly respawned Explorer starts from verified
    disk facts and archived patch autopsies without poisoned conversation history.
    """
    facts: list[VerifiedFact] = []
    rev = workflow.task.current_task
    intent_path = operator_intent_file_path(workflow.session_directory)
    intent_exists = intent_path.is_file()
    if rev is not None:
        sub = rev.task_submission
        goal_line = (
            f"Active task revision r{rev.revision_number} (`{rev.revision_file_path.resolve()}`; "
            f"full goal and constraints in `{intent_path.resolve()}`)"
            if intent_exists
            else f"Task goal: {sub.goal.strip()}"
        )
        facts.append(
            VerifiedFact(
                source=str(rev.revision_file_path.resolve()),
                fact=(
                    f"{goal_line}\n"
                    f"Workspaces root: `{workflow.workspaces_directory.resolve()}` | "
                    f"Shared directory: `{workflow.shared_directory.resolve()}` | "
                    f"Shared cache: `{workflow.shared_cache.root.resolve()}`"
                ),
            )
        )
    facts.append(
        VerifiedFact(
            source=str(workflow.shared_cache.root.resolve()),
            fact=(
                f"Shared literature cache: `{workflow.shared_cache.literature_dir.resolve()}` | "
                f"Shared external repos cache: `{workflow.shared_cache.repos_dir.resolve()}`"
            ),
        )
    )
    archive_root = (
        workflow.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "reference_shared_archive"
    )
    if archive_root.is_dir():
        archived_names = sorted(p.name for p in archive_root.iterdir() if p.is_dir())
        if archived_names:
            facts.append(
                VerifiedFact(
                    source=str(archive_root.resolve()),
                    fact=(
                        "Read-only archive of prior `--reference` `shared/` scripts & history: "
                        f"`{archive_root.resolve()}` ({', '.join(archived_names)})"
                    ),
                )
            )
    if intent_exists:
        digest = operator_intent_digest(intent_path)
        size_bytes = 0
        with suppress(OSError):
            size_bytes = intent_path.stat().st_size
        facts.append(
            VerifiedFact(
                source=str(intent_path.resolve()),
                fact=(
                    f"Task requirements & user notes (`shared/operator_intent.md`, "
                    f"sha256=`{digest}`, {size_bytes:,} bytes). Read `{intent_path.resolve()}` "
                    "in full on Turn 1 before selecting or implementing a direction."
                ),
            )
        )
    for doc_path, label in (
        (
            workflow.target_profile_path,
            "Calibrated bottleneck model & fast probes (`target_profile.md`)",
        ),
        (
            workflow.knowledge_store.session_index_path,
            "Session empirical knowledge index (`knowledge/index.md`)",
        ),
        (
            workflow.reference_landmarks_path,
            "Calibrated external reference landmarks (`reference_landmarks.json`)",
        ),
        (
            workflow.runbook_path,
            "Verified hardware units, locks & canonical commands (`experiment_runbook.md`)",
        ),
        (
            workflow.frontier_brief_path,
            "Live `#0` vs `mature` frontier scoreboard (`frontier_brief.md`)",
        ),
    ):
        if pointer := _describe_shared_document_pointer(doc_path, label=label):
            facts.append(
                VerifiedFact(
                    source=str(doc_path.resolve()),
                    fact=pointer,
                )
            )
    dead_ends = collect_recent_dead_end_autopsies(
        workflow.exploration_pool.list(),
        max_entries=6,
        latest_autopsy=latest_autopsy,
        latest_candidate_key=latest_candidate_key,
        patch_path_resolver=lambda it: (
            workflow.exploration_pool.item_file(it.exploration_id, "workspace.patch", name=it.name)
            if it.exploration_id is not None
            else None
        ),
    )
    stops_txt = (
        "; ".join(
            s.strip() for s in rev.task_submission.constraints.stop_conditions if s and s.strip()
        )
        if rev is not None
        else ""
    )
    return Turn1Briefing(
        kind="kick",
        attribution_categories=("stochastic_worker_drift",),
        clarified_stage_goal=(
            "Scope and register one cohesive, independently falsifiable mechanism hypothesis "
            "(or orthogonal synthesis / `adopted_conditions=[]` stepping stone) quickly in "
            "`SELECT_DIRECTION` so sibling slots see your active node, then run a `<15s` "
            "lower-bound or call-chain probe as Step 1 inside your isolated checkout in "
            "`IMPLEMENT_AND_PROBE` before heavy coding."
        ),
        applicable_principles=(
            "Inspect firsthand raw content beyond `git diff`: read complete post-edit target modules, upstream callers, downstream consumers, and raw `artifacts/` distributions directly rather than diff hunks or counters, and re-read relevant principle guides in full.",
            "Stand on the strongest permissible external floor (`cache/repos/`, solvers, or reference assets) at parity before layering original mechanisms, and test every prior card or recipe with a `<5-15s` capability probe on the current parent.",
            "Train and optimize along the convergence trajectory to the expected target level, open raw `artifacts/` after every run to reconcile actual vs expected metrics, and keep single-owner deep modules free of micro-helpers or newly added unit tests.",
        ),
        observed_defect_phenomena=(reason.strip(),),
        verified_code_and_env_facts=tuple(facts),
        falsified_dead_ends=dead_ends,
        invariants_and_acceptance=(
            "Preserve 100% `#0` workload, dataset, precision, and invariant parity on all `valid` runs.",
            "Keep candidate checkouts free of scratch clutter and leave shared host dependencies/harnesses to `Experimenter`.",
            *((f"Whole-task stop conditions: {stops_txt}",) if stops_txt else ()),
        ),
    )


def build_quota_failover_briefing(
    workflow: TaskDefaultWorkflow,
    slot: ExplorerSlot,
    *,
    prior_member: str,
) -> Turn1Briefing:
    """Synthesize a compact `kind='boundary'` `Turn1Briefing` preserving in-flight work across failover.

    Called off-loop via `asyncio.to_thread` by `ExplorerSeatManager` during 429 quota failover,
    over-quota live backend switches, and streak-2 window-fault seat rotations. Read-only on pool
    and workspace files.
    """
    facts: list[VerifiedFact] = []
    active_eid = slot.active_item_id
    if active_eid:
        with suppress(FileNotFoundError):
            item = workflow.exploration_pool.get(active_eid)
            item_dir = workflow.exploration_pool.item_directory(active_eid, item.name)
            ws_summary = ""
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                ws_lines = collect_workspace_numstat_lines(Path(item.code_workspace_path))
                if ws_lines:
                    ws_summary = " | Changed files: " + "; ".join(
                        ln.lstrip("- ").strip() for ln in ws_lines[:6]
                    )
            facts.append(
                VerifiedFact(
                    source=str((item_dir / item.exploration_record_path).resolve()),
                    fact=(
                        f"Preserved in-flight node `#{active_eid}` (`{item.name}`) at step "
                        f"`{slot.state}` (status=`{item.status}`, workspace=`{item.code_workspace_path}`). "
                        f"Previous account profile on `{prior_member}` hit quota exhaustion; "
                        f"continue directly from the existing workspace and `record.md` without re-starting.{ws_summary}"
                    ),
                )
            )
    hotspots_path = workflow.shared_directory / CODEBASE_HOTSPOTS_FILENAME
    if hotspots_path.is_file():
        facts.append(
            VerifiedFact(
                source=str(hotspots_path.resolve()),
                fact="Codebase hotspot symbol spans (`Lstart-Lend`) for targeted module reads.",
            )
        )
    stage_goal = (
        f"Resume candidate `#{active_eid}` in `{slot.state}` on the failover account profile, "
        f"inspecting the preserved workspace and `record.md` first before completing the current step."
        if active_eid
        else f"Resume `{slot.state}` cleanly on the failover account profile."
    )
    rev = workflow.task.current_task
    stops_txt = (
        "; ".join(
            s.strip() for s in rev.task_submission.constraints.stop_conditions if s and s.strip()
        )
        if rev is not None
        else ""
    )
    invariants = (
        *((f"Whole-task stop conditions: {stops_txt}",) if stops_txt else ()),
        "Inspect preserved workspace files and raw `artifacts/` firsthand before submitting.",
    )
    return Turn1Briefing(
        kind="boundary",
        clarified_stage_goal=stage_goal,
        verified_code_and_env_facts=tuple(facts),
        invariants_and_acceptance=invariants,
    )


def select_starting_anchor_entries(
    pool: ExplorationPool,
    pool_items: list[ExplorationItem],
    *,
    continuation_mature: ExplorationItem | None = None,
) -> list[dict[str, str]]:
    """Build a diverse, anti-poisoning menu of verified starting checkouts and unabsorbed nodes.

    Called by `_render_slot_step_body` (`SELECT_DIRECTION`) and `ExplorerPoolDriver` scratch
    checkout provisioning. Preserves continuation mature anchors, score leader, distinct mechanism
    families, earlier lean mature anchors, up to 4 unabsorbed stepping stones / orthogonal mature
    branches / reconstructible reusable retired nodes, and the clean `#0` baseline root.
    """
    ranked_mature = rank_mature_frontier_nodes(pool_items, include_baseline=True)
    baseline_item = next(
        (it for it in ranked_mature if it.exploration_id == BASELINE_ID),
        None,
    ) or next(
        (
            it
            for it in pool_items
            if it.exploration_id == BASELINE_ID
            and not it.cleanup_pending
            and it.status != "rejected"
        ),
        None,
    )
    selected: list[tuple[ExplorationItem, str]] = []
    seen_ids: set[str] = set()
    seen_families: set[str] = set()

    def add_anchor(item: ExplorationItem, role: str) -> bool:
        eid = item.exploration_id
        if not eid or eid in seen_ids:
            return False
        seen_ids.add(eid)
        if item.mechanism_family:
            seen_families.add(item.mechanism_family.lower())
        selected.append((item, role))
        return True

    if continuation_mature is not None:
        add_anchor(continuation_mature, "direct continuation from your previous turn")

    non_base_ranked = [it for it in ranked_mature if it.exploration_id != BASELINE_ID]
    scored_ranked = [it for it in non_base_ranked if it.adopted_conditions]
    primary_leader = (
        scored_ranked[0] if scored_ranked else (non_base_ranked[0] if non_base_ranked else None)
    )
    primary_leader_id = (
        primary_leader.exploration_id
        if primary_leader is not None and primary_leader.exploration_id
        else BASELINE_ID
    )

    frontier_count = 0
    if primary_leader is not None:
        top_role = (
            "current overall score leader (one option; branch elsewhere for orthogonal or leaner routes)"
            if primary_leader.adopted_conditions
            else "verified mature stepping-stone anchor"
        )
        if add_anchor(primary_leader, top_role):
            frontier_count += 1

    for candidate in non_base_ranked:
        if frontier_count >= 3:
            break
        if candidate is primary_leader:
            continue
        fam_key = candidate.mechanism_family.lower() if candidate.mechanism_family else ""
        if fam_key and fam_key not in seen_families:
            role = (
                "mature anchor from a distinct mechanism family"
                if candidate.adopted_conditions
                else "stepping-stone anchor from a distinct mechanism family"
            )
            if add_anchor(candidate, role):
                frontier_count += 1

    if frontier_count < 3 and len(scored_ranked) >= 2:
        earlier_lean = min(
            scored_ranked[1:],
            key=lambda cand: (
                int(cand.exploration_id)
                if cand.exploration_id is not None and cand.exploration_id.isdecimal()
                else 10**9
            ),
        )
        if add_anchor(
            earlier_lean,
            "earlier mature anchor (cleaner base for orthogonal paradigm branching)",
        ):
            frontier_count += 1

    unabsorbed = find_unabsorbed_adoptable_nodes(
        pool_items,
        primary_leader_id=primary_leader_id,
    )
    unabsorbed_added = 0
    leader_tag = f"#{primary_leader_id}"
    unabsorbed_groups: tuple[tuple[Sequence[ExplorationItem], str, bool], ...] = (
        (
            unabsorbed.stepping_stones,
            f"unabsorbed mature stepping stone (not yet in {leader_tag} ancestry; pass directly in parent_exploration_ids to absorb or branch)",
            False,
        ),
        (
            unabsorbed.orthogonal_mature,
            f"unabsorbed orthogonal mature branch (not yet merged into {leader_tag} ancestry; pass in parent_exploration_ids to synthesize or extend)",
            False,
        ),
        (
            unabsorbed.reusable_retired,
            f"unabsorbed retired node with reusable contributions (not yet in {leader_tag} ancestry; pair with a mature anchor in parent_exploration_ids to absorb)",
            True,
        ),
    )
    for group_items, group_role, check_reconstructible in unabsorbed_groups:
        for cand in group_items:
            if unabsorbed_added >= 4:
                break
            if check_reconstructible and not (
                is_populated_checkout_directory(cand.code_workspace_path)
                or resolve_parent_checkout_source(pool, cand.exploration_id or "") is not None
            ):
                continue
            if add_anchor(cand, group_role):
                unabsorbed_added += 1

    if baseline_item is not None:
        base_role = (
            "clean baseline root (for fresh high-ceiling paradigm departures)"
            if baseline_item.status == "mature"
            else "unmodified baseline root (measurement in flight; branch cleanly from #0 now)"
        )
        add_anchor(baseline_item, base_role)

    entries: list[dict[str, str]] = []
    for item, role in selected:
        assert item.exploration_id is not None
        pdir = pool.item_directory(item.exploration_id, item.name)
        patch_file = pdir / "workspace.patch"
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            checkout_display = item.code_workspace_path
        elif patch_file.is_file():
            checkout_display = f"archived snapshot (diff at {patch_file}; auto-restored on branch)"
        else:
            checkout_display = "archived git snapshot (auto-restored on branch)"
        entries.append(
            {
                "exploration_id": item.exploration_id,
                "name": item.name,
                "role": role,
                "mechanism_family": item.mechanism_family,
                "reusable_contributions": "; ".join(item.reusable_contributions),
                "code_workspace_path": checkout_display,
                "record_path": str(pdir / item.exploration_record_path),
            }
        )
    return entries


# ------------------------------------------------------------------
# Internal step-body rendering, research inventory, and formatting helpers
# ------------------------------------------------------------------


def _inspect_shared_cache_inventory(
    workflow: TaskDefaultWorkflow,
) -> SharedCacheInventory:
    """Read current `SharedCache` full-text literature, stub, and cloned repository names."""
    lit_entries, repo_entries = list_cached_corpus_entries(
        literature_dir=workflow.shared_cache.literature_dir,
        repos_dir=workflow.shared_cache.repos_dir,
    )
    lit_stubs = list_cached_literature_stubs(workflow.shared_cache.literature_dir)
    return SharedCacheInventory(
        cached_literature_names=tuple(p.name for p in lit_entries[:8]),
        cached_literature_stub_names=tuple(p.name for p in lit_stubs[:6]),
        cached_repo_names=tuple(p.name for p in repo_entries[:8]),
    )


def _render_slot_step_body(
    workflow: TaskDefaultWorkflow,
    slot: ExplorerSlot,
    agent: ExplorerAgent,
    *,
    template: str,
    slots: Sequence[ExplorerSlot],
    primary_study_owner_slot: int | None,
    pool_items_all: list[ExplorationItem],
    probe_pacing: ProportionalPacingSnapshot | None = None,
    shared_cache_inventory: SharedCacheInventory | None = None,
) -> _RenderedStepPrompt:
    """Render `common/user.j2` + the active small-step `.j2` template body on the event loop."""
    rev = workflow.task.current_task
    assert rev is not None
    user_hdr = workflow.render_role_prompt(
        "common/user.j2",
        {
            "viewer_workgroup": agent.workgroup.workgroup_name,
            "viewer_member": agent.get_full_name(),
        },
        exploration_id=slot.active_item_id,
    )
    register_reanchor_due = agent.reanchor_due
    compaction_reanchor_due = agent.compaction_reanchor_due
    reanchor_paths = [
        operator_intent_file_path(workflow.session_directory),
        *(
            [workflow.reference_landmarks_path]
            if workflow.reference_landmarks_path.is_file()
            else []
        ),
        *resolve_principle_paths(("eval", "oversight", "code_style")),
    ]
    hotspots_candidate = workflow.shared_directory / CODEBASE_HOTSPOTS_FILENAME
    agent.dispatched_step_turns += 1
    ctx: dict[str, Any] = {
        "feedback": slot.feedback,
        "member_specialty": agent.specialty,
        "mounted_skills": agent.mounted_skills(),
        **agent.seat_prompt_knowledge_context(workflow.knowledge_store),
        "comparison_catalog": workflow.comparison_catalog_summary(),
        "codebase_hotspots_path": hotspots_candidate if hotspots_candidate.is_file() else None,
        "compaction_reanchor_due": compaction_reanchor_due,
        "principle_reanchor_paths": reanchor_paths,
    }
    cache_inventory = (
        shared_cache_inventory if shared_cache_inventory is not None else SharedCacheInventory()
    )
    reachability = ""
    if slot.state in (
        ExplorerStep.STUDY_PRIMARY,
        ExplorerStep.SELECT_DIRECTION,
        ExplorerStep.IMPLEMENT_AND_PROBE,
        ExplorerStep.CONCLUDE_EXPLORATION,
    ):
        reachability = workflow.checkpoint.network_reachability or probe_network_reachability()
        workflow.checkpoint.network_reachability = reachability

    if slot.state == ExplorerStep.STUDY_PRIMARY:
        study_time_budget = resolve_effective_time_budget(workflow.session_directory)
        study_pacing = compute_proportional_pacing(
            time_budget_seconds=study_time_budget,
            elapsed_seconds=workflow.task.elapsed_seconds,
        )
        ctx.update(
            {
                "study_mode": slot.study_mode or "cold_start",
                "study_rounds": workflow.checkpoint.study_rounds,
                "literature_dir": workflow.shared_cache.literature_dir,
                "network_reachability": reachability,
                "time_budget_seconds": study_time_budget,
                "primary_study_target_leads": study_pacing.primary_study_target_leads,
                "primary_study_target_sources": study_pacing.primary_study_target_sources,
                "target_profile_ready_for_fast_calibration": (
                    workflow.target_profile_path.is_file()
                    and not is_uncalibrated_shell_target_profile(workflow.target_profile_path)
                ),
                "tool": "complete_primary_study",
            }
        )
    elif slot.state in (ExplorerStep.ADOPT_REFERENCE, ExplorerStep.PREPARE_BASELINE):
        ctx.update(
            {
                "can_adopt_references": bool(
                    workflow.reference_sessions and not workflow.has_baseline_item()
                ),
                "target_profile_exists": workflow.target_profile_path.is_file(),
                "adoption_tool": "submit_reference_adoption",
                "tool": "submit_exploration_item",
            }
        )
    elif slot.state == ExplorerStep.SELECT_DIRECTION:
        continuation_mature: ExplorationItem | None = None
        continuation_snapshot: ExplorationItem | None = None
        if slot.continuation_parent_id:
            with suppress(FileNotFoundError):
                cont_item = workflow.exploration_pool.get(slot.continuation_parent_id)
                if cont_item.status == "mature":
                    continuation_mature = cont_item
                else:
                    continuation_snapshot = cont_item
        if continuation_snapshot is not None and continuation_snapshot.exploration_id:
            cdir = workflow.exploration_pool.item_directory(
                continuation_snapshot.exploration_id,
                continuation_snapshot.name,
            )
            ctx["continuation_snapshot_item"] = continuation_snapshot
            ctx["continuation_snapshot_record_path"] = (
                cdir / continuation_snapshot.exploration_record_path
            )
        policy_now = workflow.effective_exploration_policy()
        items_by_id_now = {
            it.exploration_id: it for it in pool_items_all if it.exploration_id is not None
        }
        stagnant_now = compute_settled_since_primary_advance(
            pool_items_all,
            landmarks=read_reference_landmarks(workflow.session_directory),
        )
        ctx.update(
            {
                "starting_anchors": select_starting_anchor_entries(
                    workflow.exploration_pool,
                    pool_items_all,
                    continuation_mature=continuation_mature,
                ),
                "scratch_workspace_path": slot.scratch_workspace_path,
                "scratch_parent_id": slot.scratch_parent_id,
                "peer_slot_activities": _collect_peer_slot_activities(
                    slots,
                    pool_items_all,
                    viewer_slot_index=slot.slot_index,
                ),
                "synthesis_cadence_summary": format_synthesis_cadence_summary(
                    pool_items_all,
                    max_inflight_merges=policy_now.max_inflight_syntheses,
                    min_non_merge_spacing=policy_now.min_non_merge_nodes_between_syntheses,
                ),
                "eval_turnaround_summary": summarize_evaluation_turnaround_telemetry(
                    pool_items_all
                ),
                "top_bottleneck_summary": extract_target_profile_top_bottleneck(
                    workflow.shared_directory,
                    max_chars=240,
                ),
                "dead_end_triples": extract_dead_end_triples(
                    pool_items_all,
                    items_by_id_now,
                    limit=5,
                ),
                "suggested_direction": slot.suggested_direction,
                "settled_since_primary_advance": stagnant_now,
                "network_reachability": reachability,
                "cached_literature_names": list(cache_inventory.cached_literature_names),
                "cached_literature_stub_names": list(cache_inventory.cached_literature_stub_names),
                "cached_repo_names": list(cache_inventory.cached_repo_names),
                "time_budget_seconds": resolve_effective_time_budget(workflow.session_directory),
                "tool": "submit_exploration_item",
                "study_tool": "request_primary_study",
            }
        )
    elif slot.state in (ExplorerStep.IMPLEMENT_AND_PROBE, ExplorerStep.CONCLUDE_EXPLORATION):
        active_item_id = slot.active_item_id
        if active_item_id is None:
            raise RuntimeError(
                f"Explorer slot #{slot.slot_index} cannot render `{slot.state}` without an active_item_id."
            )
        if (
            slot.state == ExplorerStep.CONCLUDE_EXPLORATION
            and active_item_id == BASELINE_ID
            and workflow.checkpoint.baseline_measured_profile_sha256 is None
        ):
            workflow.record_baseline_measured_profile_digest()
        item = workflow.exploration_pool.get(active_item_id)
        if (
            slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
            and active_item_id != BASELINE_ID
            and not item.prior_stage_evaluations
            and not item.experiment_result
        ):
            ctx["active_peer_summaries"] = [
                f"`#{peer.exploration_id}` {peer.name} ({peer.status})"
                for peer in pool_items_all
                if peer.exploration_id not in (None, BASELINE_ID, active_item_id)
                and peer.status in ACTIVE_EXPLORATION_STATUSES
            ]
        item_dir = workflow.exploration_pool.item_directory(active_item_id, item.name)
        parent_ws: list[tuple[str, str]] = []
        for pid in item.parent_exploration_ids:
            with suppress(FileNotFoundError):
                p_it = workflow.exploration_pool.get(pid)
                if p_it.code_workspace_path and Path(p_it.code_workspace_path).is_dir():
                    parent_ws.append((pid, p_it.code_workspace_path))
        primary_parent_id = item.parent_exploration_ids[0] if item.parent_exploration_ids else None
        primary_parent_fallback = bool(
            primary_parent_id
            and item.provisioned_from_parent_id
            and item.provisioned_from_parent_id != primary_parent_id
        )
        report_md_candidate = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
        recorded_measurement_lines: list[str] = []
        expectation_reconciliation_lines: list[str] = []
        if slot.state == ExplorerStep.CONCLUDE_EXPLORATION and item.measurements:
            items_by_id = {
                it.exploration_id: it for it in pool_items_all if it.exploration_id is not None
            }
            base_idx, m_groups = group_measurements(pool_items_all)
            baselines_by_key = {
                k: comparison_baseline(obs, base_idx)
                for k, obs in comparable_groups(pool_items_all, m_groups).items()
            }
            m_rows, align_notes = format_recorded_measurement_comparisons(
                item,
                items_by_id,
                baselines_by_key,
                read_reference_landmarks(workflow.session_directory),
            )
            recorded_measurement_lines = [*m_rows, *align_notes]
            expectation_reconciliation_lines = format_node_expectation_reconciliation(
                item,
                items_by_id,
                baselines_by_key,
            )
        mature_non_baseline_count = sum(
            1
            for it in pool_items_all
            if it.exploration_id not in (None, BASELINE_ID) and it.status == "mature"
        )
        ctx.update(
            {
                "exploration_item": item,
                "exploration_record_path": item_dir / item.exploration_record_path,
                "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
                "experiment_report_json_path": item_dir / EXPERIMENT_REPORT_FILENAME,
                "experiment_report_markdown_path": (
                    report_md_candidate if report_md_candidate.is_file() else None
                ),
                "recorded_measurement_lines": recorded_measurement_lines,
                "expectation_reconciliation_lines": expectation_reconciliation_lines,
                "eval_turnaround_summary": summarize_evaluation_turnaround_telemetry(
                    pool_items_all
                ),
                "time_budget_seconds": (
                    probe_pacing.time_budget_seconds if probe_pacing is not None else None
                ),
                "remaining_time_seconds": (
                    probe_pacing.remaining_time_seconds if probe_pacing is not None else None
                ),
                "estimated_remaining_cycles": (
                    probe_pacing.estimated_remaining_cycles if probe_pacing is not None else None
                ),
                "free_eval_units_count": len(workflow.experiments.free_units()),
                "total_eval_units_count": len(workflow.experiments.resource_units),
                "mature_non_baseline_count": mature_non_baseline_count,
                "network_reachability": reachability,
                "cached_literature_names": list(cache_inventory.cached_literature_names),
                "cached_literature_stub_names": list(cache_inventory.cached_literature_stub_names),
                "cached_repo_names": list(cache_inventory.cached_repo_names),
                "parent_workspaces": parent_ws,
                "parent_workspace_path": parent_ws[0][1] if parent_ws else None,
                "primary_parent_id": primary_parent_id,
                "primary_parent_fallback": primary_parent_fallback,
                "provisioned_from_parent_id": item.provisioned_from_parent_id,
                "calibrate_target_profile": (
                    active_item_id == BASELINE_ID
                    and not workflow.checkpoint.target_profile_baseline_calibrated
                    and primary_study_owner_slot in (None, slot.slot_index)
                ),
                "inline_fast_screen_available": (
                    slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                    and active_item_id != BASELINE_ID
                    and workflow.experiments.deterministic.can_run_inline_fast_screen(
                        active_item_id,
                        required_units=item.required_units,
                    )
                ),
                "tool": (
                    "submit_exploration_update"
                    if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                    else "submit_next_action"
                ),
            }
        )

    body = workflow.render_role_prompt(
        template,
        ctx,
        exploration_id=slot.active_item_id,
    )
    merged = merge_prompts([user_hdr, body])
    active_ws: Path | None = None
    slot_rows: list[str] = [
        f"- Slot #{slot.slot_index}: step=`{slot.state}`, active_node=`{slot.active_item_id or 'none'}`"
    ]
    if slot.active_item_id:
        with suppress(FileNotFoundError):
            active_node = workflow.exploration_pool.get(slot.active_item_id)
            if active_node.code_workspace_path and Path(active_node.code_workspace_path).is_dir():
                active_ws = Path(active_node.code_workspace_path).resolve()
            slot_rows.append(
                f"- Active node `#{slot.active_item_id}` (`{active_node.name}`): "
                f"parents={list(active_node.parent_exploration_ids)}, "
                f"provisioned_base=`#{active_node.provisioned_from_parent_id or 'root'}`, "
                f"workspace=`{active_node.code_workspace_path}`"
            )
    elif slot.scratch_workspace_path and Path(slot.scratch_workspace_path).is_dir():
        active_ws = Path(slot.scratch_workspace_path).resolve()
        slot_rows.append(
            f"- Pre-provisioned `SELECT_DIRECTION` CoW scratch checkout: "
            f"`{slot.scratch_workspace_path}` (base=`#{slot.scratch_parent_id or BASELINE_ID}`)"
        )
    if slot.suggested_direction:
        slot_rows.append(f"- Queued requested direction: {slot.suggested_direction}")
    if slot.feedback:
        slot_rows.append(f"- Active step feedback: {slot.feedback}")
    return _RenderedStepPrompt(
        merged_prompt=merged,
        slot_rows=tuple(slot_rows),
        active_workspace=active_ws,
        register_reanchor_due=register_reanchor_due,
    )


def _collect_peer_slot_activities(
    slots: Sequence[ExplorerSlot],
    pool_items: list[ExplorationItem],
    *,
    viewer_slot_index: int,
) -> list[str]:
    """Summarize active peer Explorer slots' in-flight nodes, parent sets, skills, or live focuses."""
    items_by_id = {it.exploration_id: it for it in pool_items if it.exploration_id is not None}
    activities: list[str] = []
    for peer in slots:
        if peer.slot_index == viewer_slot_index:
            continue
        label = (
            peer.agent.agent_name
            if peer.agent is not None
            else (peer.saved_agent_name or f"explorer-{peer.slot_index + 1}")
        )
        skills_tag = ""
        if peer.agent is not None:
            peer_cfg = peer.agent.agent_runtime.agent_config
            if peer_cfg.skills:
                mounted = [s.slug for s in peer.agent.mounted_skills()]
                if mounted:
                    skills_tag += f", skills: {', '.join(mounted)}"
            if peer_cfg.knowledge:
                mounted_kbs = [kb.slug for kb in peer.agent.mounted_knowledge()]
                if mounted_kbs:
                    skills_tag += f", knowledge: {', '.join(mounted_kbs)}"
        if peer.active_item_id and peer.active_item_id in items_by_id:
            active_it = items_by_id[peer.active_item_id]
            if active_it.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            fam_txt = (
                f", family `{active_it.mechanism_family}`" if active_it.mechanism_family else ""
            )
            unique_parents = list(dict.fromkeys(active_it.parent_exploration_ids))
            parents_txt = ", ".join(f"#{pid}" for pid in unique_parents) or "root"
            merge_tag = " [multi-parent merge]" if len(unique_parents) > 1 else ""
            desc_clean = " ".join((active_it.description or "").split())
            desc_preview = (
                f" — {desc_clean[:120]}{'...' if len(desc_clean) > 120 else ''}"
                if desc_clean
                else ""
            )
            activities.append(
                f"`{label}` on `#{peer.active_item_id}` ({active_it.name}{fam_txt}, "
                f"parents: {parents_txt}{merge_tag}, step `{peer.state}`{skills_tag}){desc_preview}"
            )
        elif (
            peer.state == ExplorerStep.SELECT_DIRECTION
            and peer.active_item_id is None
            and not peer.no_viable_direction_parked
            and (peer.agent is not None or bool(peer.suggested_direction))
        ):
            anchor_tag = (
                f" from `#{peer.scratch_parent_id}`"
                if peer.scratch_parent_id
                else (
                    f" continuing `#{peer.continuation_parent_id}`"
                    if peer.continuation_parent_id
                    else ""
                )
            )
            spec_tag = (
                f", specialty: {peer.agent.specialty}"
                if (peer.agent is not None and peer.agent.specialty)
                else ""
            )
            if peer.suggested_direction:
                request = " ".join(peer.suggested_direction.split())
                preview = request[:140] + ("..." if len(request) > 140 else "")
                activities.append(
                    f"`{label}` selecting direction{anchor_tag}{spec_tag}{skills_tag}: {preview} "
                    "(pick an orthogonal bottleneck or distinct starting anchor)"
                )
            else:
                activities.append(
                    f"`{label}` actively selecting direction{anchor_tag}{spec_tag}{skills_tag} "
                    "(pick an orthogonal bottleneck or distinct starting anchor to avoid collision)"
                )
        elif peer.state == ExplorerStep.STUDY_PRIMARY:
            mode_lbl = peer.study_mode or "cold_start"
            activities.append(f"`{label}` running `study_primary` (`{mode_lbl}`){skills_tag}")
    return activities


def _describe_shared_document_pointer(path: Path, *, label: str) -> str:
    """Summarize `path` with its resolved disk location, byte size, and live section anchors."""
    if not path.is_file():
        return ""
    with suppress(OSError):
        raw = path.read_text(encoding="utf-8", errors="replace")
        if not raw.strip():
            return ""
        size_bytes = path.stat().st_size
        resolved = path.resolve()
        if path.suffix.lower() == ".json":
            top_keys: list[str] = []
            with suppress(json.JSONDecodeError, TypeError, ValueError):
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    top_keys = [str(k) for k in parsed]
                elif isinstance(parsed, list):
                    return (
                        f"{label}: `{resolved}` ({size_bytes:,} bytes, {len(parsed)} JSON entries). "
                        "Read directly from disk."
                    )
            keys_note = f", keys: {', '.join(f'`{k}`' for k in top_keys)}" if top_keys else ""
            return (
                f"{label}: `{resolved}` ({size_bytes:,} bytes{keys_note}). Read directly from disk."
            )
        headings = [
            line.strip()
            for line in raw.splitlines()
            if line.lstrip().startswith("#") and line.strip().lstrip("#").strip()
        ]
        anchors_note = f"; sections: {', '.join(f'`{h}`' for h in headings)}" if headings else ""
        return (
            f"{label}: `{resolved}` ({size_bytes:,} bytes{anchors_note}). "
            "Read the full sections directly from disk."
        )
    return ""
