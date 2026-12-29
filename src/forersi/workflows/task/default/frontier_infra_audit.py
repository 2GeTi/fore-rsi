# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure read-only frontier infrastructure gap auditing and idle efficiency brief synthesis.

Owns zero mutable state. Scans `shared/`, current frontier `artifacts/`, and `ExplorationPool`
snapshots in a single pass to decide whether idle hardware units should wake `Experimenter` for
`proactive_frontier_infra` polishing and to render objective turnaround/gap briefs:

    ExplorationPool + shared/ + #<frontier>/artifacts/
        --> inspect_frontier_diagnostic_freshness() (single-pass mtime & artifact scan)
            +-- audit_frontier_infra_gaps()       --> missing #0 references / stale findings / hot-reload / replay
            +-- build_idle_efficiency_brief()     --> 3-line launch-split, turnaround, & diagnostic-freshness ledger
            +-> should_wake_proactive_infra_on_frontier() --> gap or amortized positive-ROI wake decision
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.workflow_runtimes.evaluation.report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    format_seconds,
    summarize_evaluation_turnaround_telemetry,
    summarize_execution_efficiency,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import resolve_session_proportional_pacing

from .experiment_timing import calibrate_experiment_duration_estimate

if TYPE_CHECKING:
    from .experimenter_agent import ExperimenterAgent
    from .experimenter_driver import ExperimentLeaseTable
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ARTIFACTS_DIR_NAME",
    "FrontierDiagnosticSnapshot",
    "audit_frontier_infra_gaps",
    "build_idle_efficiency_brief",
    "count_settled_evaluations",
    "has_idle_proactive_infra_window",
    "inspect_frontier_diagnostic_freshness",
    "prepare_idle_infra_snapshot",
    "resolve_proactive_infra_frontier_item",
    "should_wake_proactive_infra_on_frontier",
]

ARTIFACTS_DIR_NAME = "artifacts"
_STANDARD_SHARED_DOCS: frozenset[str] = frozenset(
    {
        "operator_intent.md",
        "target_profile.md",
        "experiment_runbook.md",
        "reference_landmarks.json",
        "codebase_hotspots.md",
        "upstream_graduation.md",
    }
)


@dataclass(frozen=True, slots=True)
class FrontierDiagnosticSnapshot:
    """Single-pass filesystem snapshot of `shared/` scripts and frontier diagnostic freshness."""

    shared_names: tuple[str, ...]
    artifact_names: tuple[str, ...]
    latest_diag_rel: str | None
    latest_diag_mtime: float | None
    frontier_mtime: float | None
    settled_since_diag: int

    def is_stale_for(self, frontier_id: str) -> bool:
        """Return `True` when `latest_diag_mtime` predates non-`#0` `frontier_id` settlement."""
        return bool(
            frontier_id != BASELINE_ID
            and self.latest_diag_mtime is not None
            and self.frontier_mtime is not None
            and self.latest_diag_mtime + 1.0 < self.frontier_mtime
        )


def count_settled_evaluations(
    workflow: TaskDefaultWorkflow,
    pool_items: Sequence[ExplorationItem] | None = None,
) -> int:
    """Count non-rejected, non-imported nodes carrying settled empirical measurements.

    Purpose:
        Track empirical evaluation progress so `proactive_frontier_infra` rescans the same
        frontier only after new empirical results land.
    Callers:
        `ExperimenterMaintenanceController.maybe_run_proactive_frontier_infra`.
    Outputs & side effects:
        Pure read-only `int >= 0`; zero mutations.
    Failure & rollback invariants:
        Returns `0` when the pool is empty; never writes to SQLite or disk.
    """
    items = list(pool_items) if pool_items is not None else workflow.exploration_pool.list()
    return sum(
        1
        for it in items
        if it.exploration_id
        and it.reused_from is None
        and it.status != "rejected"
        and (bool(it.measurements) or bool(it.prior_stage_evaluations))
    )


def resolve_proactive_infra_frontier_item(
    workflow: TaskDefaultWorkflow,
    *,
    pool_items: Sequence[ExplorationItem] | None = None,
) -> ExplorationItem | None:
    """Return the latest measured `#0` baseline or `mature` frontier node eligible for idle infra polish.

    Purpose:
        Identify the canonical frontier anchor node whose workspace, artifacts, and measurements
        govern idle infrastructure auditing.
    Callers:
        `ExperimenterMaintenanceController.maybe_run_proactive_frontier_infra` and
        `has_idle_proactive_infra_window`.
    Outputs & side effects:
        Pure read-only `ExplorationItem | None`; zero mutations.
    Failure & rollback invariants:
        Returns `None` when no measured `#0` or `mature` node exists yet.
    """
    items = list(pool_items) if pool_items is not None else workflow.exploration_pool.list()
    if not items:
        return None
    measured_mature = [
        it
        for it in items
        if it.exploration_id
        and it.status == "mature"
        and any(m.status == "valid" and m.value is not None for m in it.measurements)
    ]
    if measured_mature:
        non_base_ranked = rank_mature_frontier_nodes(measured_mature)
        if non_base_ranked and measured_mature[-1].exploration_id == BASELINE_ID:
            return non_base_ranked[0]
        return measured_mature[-1]
    base_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    if base_item is not None and any(
        m.status == "valid" and m.value is not None for m in base_item.measurements
    ):
        return base_item
    return None


def inspect_frontier_diagnostic_freshness(
    workflow: TaskDefaultWorkflow,
    frontier_item: ExplorationItem,
    items: Sequence[ExplorationItem],
) -> FrontierDiagnosticSnapshot:
    """Inspect `shared/` and frontier `artifacts/` once and compare diagnostic mtime vs settlement.

    Purpose:
        Capture shared script names, frontier artifact names, latest diagnostic/profile mtime,
        and count of settled evaluations newer than that diagnostic in one filesystem pass.
    Callers:
        `prepare_idle_infra_snapshot`, `audit_frontier_infra_gaps`, `build_idle_efficiency_brief`,
        and `should_wake_proactive_infra_on_frontier`.
    Outputs & side effects:
        Pure read-only `FrontierDiagnosticSnapshot`; zero mutations.
    Failure & rollback invariants:
        Tolerates transient `OSError` on missing or concurrent directories without raising.
    """
    fid = frontier_item.exploration_id or BASELINE_ID
    shared_dir = workflow.shared_directory
    frontier_dir = workflow.exploration_pool.item_directory(fid, frontier_item.name)
    frontier_artifacts = frontier_dir / ARTIFACTS_DIR_NAME
    shared_names: list[str] = []
    artifact_names: list[str] = []
    latest_diag_rel: str | None = None
    latest_diag_mtime: float | None = None

    def _record_diag_candidate(path: Path, rel_low: str, display_rel: str) -> None:
        nonlocal latest_diag_rel, latest_diag_mtime
        base_name = rel_low.rsplit("/", 1)[-1]
        if base_name in _STANDARD_SHARED_DOCS or rel_low.startswith("messages/"):
            return
        if base_name != "findings.json" and not (
            any(
                tok in base_name
                for tok in ("findings", "inventory", "profile", "trace", "bottleneck")
            )
            and base_name.endswith((".json", ".csv", ".txt", ".md"))
        ):
            return
        with suppress(OSError):
            mtime = path.stat().st_mtime
            if latest_diag_mtime is None or mtime > latest_diag_mtime:
                latest_diag_mtime = mtime
                latest_diag_rel = display_rel

    for scan_root, bucket, prefix in (
        (shared_dir, shared_names, "shared"),
        (frontier_artifacts, artifact_names, f"#{fid}/artifacts"),
    ):
        if not scan_root.is_dir():
            continue
        with suppress(OSError):
            for p in scan_root.rglob("*"):
                if not p.is_file() or any(
                    part.startswith(".") or part == "__pycache__"
                    for part in p.relative_to(scan_root).parts
                ):
                    continue
                rel_posix = p.relative_to(scan_root).as_posix()
                rel_low = rel_posix.lower()
                bucket.append(rel_low)
                _record_diag_candidate(p, rel_low, f"{prefix}/{rel_posix}")

    frontier_mtimes = []
    for anchor in (frontier_dir / EXPERIMENT_REPORT_FILENAME, frontier_dir / "record.md"):
        with suppress(OSError):
            if anchor.is_file():
                frontier_mtimes.append(anchor.stat().st_mtime)
    frontier_mtime = max(frontier_mtimes) if frontier_mtimes else None

    settled_since_diag = 0
    if latest_diag_mtime is not None:
        for it in items:
            if not it.exploration_id or it.reused_from is not None or it.status == "rejected":
                continue
            rep_file = (
                workflow.exploration_pool.item_directory(it.exploration_id, it.name)
                / EXPERIMENT_REPORT_FILENAME
            )
            with suppress(OSError):
                if rep_file.is_file() and rep_file.stat().st_mtime > latest_diag_mtime + 1.0:
                    settled_since_diag += 1

    return FrontierDiagnosticSnapshot(
        shared_names=tuple(shared_names),
        artifact_names=tuple(artifact_names),
        latest_diag_rel=latest_diag_rel,
        latest_diag_mtime=latest_diag_mtime,
        frontier_mtime=frontier_mtime,
        settled_since_diag=settled_since_diag,
    )


def build_idle_efficiency_brief(
    workflow: TaskDefaultWorkflow,
    frontier_item: ExplorationItem,
    *,
    pool_items: Sequence[ExplorationItem] | None = None,
    diag: FrontierDiagnosticSnapshot | None = None,
) -> list[str]:
    """Build a domain-neutral 3-line evaluation turnaround and artifact-freshness ledger.

    Purpose:
        Give `Experimenter` concise factual launch-split, turnaround, and on-disk diagnostic
        freshness context during idle `proactive_frontier_infra` turns.
    Callers:
        `prepare_idle_infra_snapshot`.
    Outputs & side effects:
        Pure read-only `list[str]`; zero mutations.
    Failure & rollback invariants:
        Tolerates empty pools and missing timing fields without raising.
    """
    items = list(pool_items) if pool_items is not None else workflow.exploration_pool.list()
    fid = frontier_item.exploration_id or BASELINE_ID
    exec_eff = summarize_execution_efficiency(items)

    recent_tags: list[str] = []
    for it in items:
        if not it.exploration_id or it.reused_from is not None or it.status == "rejected":
            continue
        stage_tuples = [
            (
                st.execution_mode,
                st.startup_load_seconds,
                st.active_eval_seconds,
                float(st.duration_seconds) if st.duration_seconds > 0 else 0.0,
            )
            for st in it.prior_stage_evaluations
        ]
        if (
            it.experiment_result is not None
            or it.measurements
            or it.execution_mode is not None
            or it.startup_load_seconds is not None
            or it.active_eval_seconds is not None
            or (it.experiment_duration_seconds or 0) > 0
        ):
            stage_tuples.append(
                (
                    it.execution_mode,
                    it.startup_load_seconds,
                    it.active_eval_seconds,
                    float(it.experiment_duration_seconds or 0),
                )
            )
        for mode, load_s, eval_s, wall_s in stage_tuples:
            timed_span = (
                float(load_s or 0.0) + float(eval_s or 0.0)
                if (load_s is not None or eval_s is not None)
                else 0.0
            )
            effective_dur = timed_span if timed_span > 0.0 else wall_s
            span_txt = (
                f"load {round(float(load_s or 0.0))}s / eval {round(float(eval_s or 0.0))}s"
                if (load_s is not None or eval_s is not None)
                else (
                    format_seconds(round(effective_dur))
                    if effective_dur > 0.0
                    else "unrecorded duration"
                )
            )
            recent_tags.append(f"`#{it.exploration_id}` {mode or 'unclassified'} ({span_txt})")

    recent_clause = f"; latest runs: {', '.join(recent_tags[-4:])}" if recent_tags else ""
    lines = [
        f"Launch & timing split across {exec_eff.total_runs} evaluation(s): "
        f"{exec_eff.format_summary()}{recent_clause}."
    ]
    if turnaround_line := summarize_evaluation_turnaround_telemetry(items):
        lines.append(f"Turnaround & screening funnel: {turnaround_line}.")

    snapshot = diag or inspect_frontier_diagnostic_freshness(workflow, frontier_item, items)
    helper_scripts = sum(
        1
        for name in snapshot.shared_names
        if name.endswith((".py", ".sh", ".bash")) and not name.startswith("messages/")
    )
    if snapshot.latest_diag_rel is not None and snapshot.latest_diag_mtime is not None:
        if snapshot.is_stale_for(fid) or snapshot.settled_since_diag > 0:
            lag_note = (
                f"{snapshot.settled_since_diag} evaluated node(s) settled since its last update"
                if snapshot.settled_since_diag > 0
                else f"older than frontier `#{fid}` settlement"
            )
            lines.append(
                f"On-disk diagnostics vs current frontier `#{fid}`: `{snapshot.latest_diag_rel}` "
                f"is behind `#{fid}` ({lag_note}); `shared/` currently holds {helper_scripts} script(s)."
            )
        else:
            lines.append(
                f"On-disk diagnostics vs current frontier `#{fid}`: `{snapshot.latest_diag_rel}` "
                f"is current with `#{fid}` (`shared/` holds {helper_scripts} script(s))."
            )
    else:
        lines.append(
            f"On-disk diagnostics vs current frontier `#{fid}`: `shared/` holds "
            f"{helper_scripts} reusable script(s) and no separate diagnostic/profile file yet."
        )
    return lines


def audit_frontier_infra_gaps(
    workflow: TaskDefaultWorkflow,
    frontier_item: ExplorationItem,
    agent: ExperimenterAgent | None,
    *,
    pool_items: Sequence[ExplorationItem] | None = None,
    diag: FrontierDiagnosticSnapshot | None = None,
) -> list[str]:
    """Audit missing or stale on-disk frontier evaluation, diagnostic, and mounted-skill artifacts.

    Purpose:
        Detect concrete objective infrastructure gaps: uncalibrated `#0` fast-screen reference
        conditions, missing/stale `findings.json` or profiling traces declared by mounted skills,
        unstaged live hot-reload harnesses, and unstaged sublayer capture/replay scripts.
    Callers:
        `prepare_idle_infra_snapshot`, `should_wake_proactive_infra_on_frontier`, and
        `ExperimenterMaintenanceController.maybe_run_proactive_frontier_infra` (post-turn convergence check).
    Outputs & side effects:
        Pure read-only `list[str]`; zero mutations.
    Failure & rollback invariants:
        Tolerates unreadable skill files or missing cache directories via `suppress(OSError)`.
    """
    fid = frontier_item.exploration_id or BASELINE_ID
    items = list(pool_items) if pool_items is not None else workflow.exploration_pool.list()
    gaps: list[str] = []

    base_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    if base_item is not None:
        base_covered = {
            (m.condition, m.metric)
            for m in base_item.measurements
            if m.status in ("valid", "reference") and m.value is not None
        }
        missing_screen_pairs: list[str] = []
        seen_screen: set[tuple[str, str]] = set()
        for cand in items:
            if cand.exploration_id == BASELINE_ID or cand.status == "rejected":
                continue
            for row in (
                *cand.measurements,
                *(m for st in cand.prior_stage_evaluations for m in st.measurements),
            ):
                pair = (row.condition, row.metric)
                if (
                    row.status == "reference"
                    and row.value is not None
                    and pair not in base_covered
                    and pair not in seen_screen
                ):
                    seen_screen.add(pair)
                    missing_screen_pairs.append(f"`{row.condition} / {row.metric}`")
        if missing_screen_pairs:
            shown = ", ".join(missing_screen_pairs[:5])
            more = (
                f" (+{len(missing_screen_pairs) - 5} more)"
                if len(missing_screen_pairs) > 5
                else ""
            )
            gaps.append(
                f"Missing `#0` fast-screen `status='reference'` baseline(s) for active screen "
                f"condition(s) {shown}{more}: measure on unedited `#0` and commit via "
                "`record_baseline_reference_measurements`."
            )

    mounted = agent.mounted_skills() if agent is not None else tuple(workflow.session_skills)
    if not mounted:
        return gaps

    shared_dir = workflow.shared_directory
    snapshot = diag or inspect_frontier_diagnostic_freshness(workflow, frontier_item, items)
    all_names = (*snapshot.shared_names, *snapshot.artifact_names)
    diag_stale_for_frontier = snapshot.is_stale_for(fid)

    findings_skills: list[str] = []
    profile_skills: list[str] = []
    hot_skills: list[str] = []
    replay_skills: list[str] = []
    for sk in mounted:
        slug_low = sk.slug.lower()
        body_low = sk.description.lower()
        with suppress(OSError):
            body_low = sk.skill_file.read_text(encoding="utf-8", errors="replace").lower()
        if "findings.json" in body_low:
            findings_skills.append(f"`{sk.slug}`")
        elif "profile" in slug_low or "stage_trace_inventory" in body_low:
            profile_skills.append(f"`{sk.slug}`")
        if (
            "hot-reload" in slug_low
            or "hot_hook" in body_low
            or "hot_rebind" in body_low
            or "hot_extension" in body_low
        ):
            hot_skills.append(f"`{sk.slug}`")
        if "replay-layer" in slug_low or "layer_capture_replay" in body_low:
            replay_skills.append(f"`{sk.slug}`")

    if findings_skills and not any(name.endswith("findings.json") for name in all_names):
        gaps.append(
            f"Mounted diagnostic skill(s) {', '.join(findings_skills)} declare `findings.json`, "
            f"but `{shared_dir / 'findings.json'}` has not been produced on disk yet for "
            f"frontier `#{fid}`."
        )
    elif findings_skills and diag_stale_for_frontier:
        lag_clause = (
            f" ({snapshot.settled_since_diag} evaluated node(s) settled since `{snapshot.latest_diag_rel}` was updated)"
            if snapshot.settled_since_diag > 0
            else ""
        )
        gaps.append(
            f"Mounted diagnostic skill(s) {', '.join(findings_skills)} have stale diagnostic "
            f"output `{snapshot.latest_diag_rel}` predating current frontier `#{fid}`{lag_clause}; "
            f"re-profile `#{fid}` into `{shared_dir / 'findings.json'}` so Explorers target "
            "live bottleneck shares."
        )
    elif profile_skills and snapshot.latest_diag_rel is None:
        gaps.append(
            f"Mounted profiling skill(s) {', '.join(profile_skills)} have no stage/hotspot "
            f"profile output staged in `{shared_dir}/` for frontier `#{fid}` yet."
        )
    elif profile_skills and diag_stale_for_frontier:
        gaps.append(
            f"Mounted profiling skill(s) {', '.join(profile_skills)} output `{snapshot.latest_diag_rel}` "
            f"predates current frontier `#{fid}`; refresh the profile against `#{fid}`."
        )

    exec_eff = summarize_execution_efficiency(items)
    has_hot_harness = any(
        any(tok in name for tok in ("hot_hook", "hot_rebind", "hot_extension", "hot_reload"))
        for name in snapshot.shared_names
    )
    if hot_skills and (
        not has_hot_harness or (exec_eff.cold_start_runs >= 1 and exec_eff.warm_or_hot_runs == 0)
    ):
        gaps.append(
            f"Mounted live hot-reload skill(s) {', '.join(hot_skills)} have "
            f"{exec_eff.warm_or_hot_runs}/{max(1, exec_eff.classified_runs)} warm/hot runs "
            f"and hot_harness_staged={has_hot_harness}; stage and end-to-end verify a live "
            f"hot-reload or resident warm-reuse harness in `{shared_dir}/` against "
            f"frontier `#{fid}` (keeping healthy warm services alive across queue lulls)."
        )

    if replay_skills:
        has_replay = any(
            any(tok in name for tok in ("capture", "replay")) for name in snapshot.shared_names
        )
        if not has_replay and workflow.shared_cache.root.is_dir():
            with suppress(OSError):
                has_replay = any(
                    "capture" in p.name.lower()
                    for p in workflow.shared_cache.root.rglob("*")
                    if p.is_dir()
                )
        if not has_replay:
            gaps.append(
                f"Mounted sublayer replay skill(s) {', '.join(replay_skills)} have no staged "
                f"`<5s` capture/replay script or snapshot in `{shared_dir}/` or "
                f"`{workflow.shared_cache.root}/` yet."
            )

    return gaps


def prepare_idle_infra_snapshot(
    workflow: TaskDefaultWorkflow,
    frontier_item: ExplorationItem,
    agent: ExperimenterAgent | None,
) -> tuple[list[str], list[str]]:
    """Collect `(objective_infra_gaps, idle_efficiency_brief)` off the event loop in one disk scan.

    Purpose:
        Share a single pool list and `FrontierDiagnosticSnapshot` scan between gap auditing and
        efficiency brief rendering before invoking `proactive_frontier_infra`.
    Callers:
        `ExperimenterMaintenanceController.maybe_run_proactive_frontier_infra` via `asyncio.to_thread`.
    Outputs & side effects:
        Pure read-only `(gaps, brief)` tuple; zero mutations.
    Failure & rollback invariants:
        Read-only; safe to run off-loop on worker threads.
    """
    items = workflow.exploration_pool.list()
    diag = inspect_frontier_diagnostic_freshness(workflow, frontier_item, items)
    gaps = audit_frontier_infra_gaps(
        workflow,
        frontier_item,
        agent,
        pool_items=items,
        diag=diag,
    )
    brief = build_idle_efficiency_brief(
        workflow,
        frontier_item,
        pool_items=items,
        diag=diag,
    )
    return gaps, brief


def should_wake_proactive_infra_on_frontier(
    table: ExperimentLeaseTable,
    frontier_item: ExplorationItem,
    agent: ExperimenterAgent | None,
    *,
    prior_frontier_id: str | None,
) -> bool:
    """Return `True` only when concrete gaps or amortized positive-ROI turnaround opportunities exist.

    Purpose:
        Prevent zero-yield idle waking when the frontier already has fresh diagnostics, amortized
        eval cost does not justify an extra turn, or turnaround overhead is already low.
    Callers:
        `ExperimenterMaintenanceController.maybe_run_proactive_frontier_infra` (via `asyncio.to_thread`) and
        `has_idle_proactive_infra_window`.
    Outputs & side effects:
        Pure read-only `bool`; zero mutations.
    Failure & rollback invariants:
        Read-only; safe to invoke either on-loop (fast check) or off-loop.
    """
    workflow = table.workflow
    items = workflow.exploration_pool.list()
    diag = inspect_frontier_diagnostic_freshness(workflow, frontier_item, items)
    if audit_frontier_infra_gaps(
        workflow,
        frontier_item,
        agent,
        pool_items=items,
        diag=diag,
    ):
        return True

    screen_sec, has_screen = calibrate_experiment_duration_estimate(items, "screen")
    full_sec, has_full = calibrate_experiment_duration_estimate(items, "full")
    total_load = 0.0
    total_span = 0.0
    timed_runs = 0
    for it in items:
        if not it.exploration_id or it.reused_from is not None or it.status == "rejected":
            continue
        for load_s, eval_s in (
            *(
                (st.startup_load_seconds, st.active_eval_seconds)
                for st in it.prior_stage_evaluations
            ),
            (it.startup_load_seconds, it.active_eval_seconds),
        ):
            if load_s is not None and eval_s is not None and (load_s + eval_s) > 0.0:
                total_load += float(load_s)
                total_span += float(load_s) + float(eval_s)
                timed_runs += 1

    avg_load_sec = (total_load / timed_runs) if timed_runs > 0 else 0.0
    pacing = resolve_session_proportional_pacing(
        workflow.session_directory,
        usage=workflow.cached_usage_summary,
        active_seconds=workflow.task.elapsed_seconds,
        eval_duration_p50_seconds=(float(full_sec) if has_full else None),
    )
    needs_initial_contract = prior_frontier_id is None and table.deterministic.contract is None
    amortized = pacing.is_proactive_infra_amortized(
        eval_duration_p50_seconds=(float(full_sec) if has_full else 0.0),
        startup_load_p50_seconds=avg_load_sec,
        explorer_slots=max(1, workflow.authorized_explorer_slots()),
        include_deterministic_contract_savings=needs_initial_contract,
    )
    if not amortized:
        return False

    if needs_initial_contract:
        return True

    if has_screen and has_full and full_sec >= 30 and (screen_sec / float(full_sec)) >= 0.55:
        return True

    if (
        timed_runs >= 2
        and (total_span / timed_runs) >= 20.0
        and (total_load / total_span) >= 0.45
    ):
        return True

    if prior_frontier_id and prior_frontier_id != frontier_item.exploration_id:
        has_diag_or_heavy = diag.latest_diag_rel is not None or (has_full and full_sec >= 60)
        if has_diag_or_heavy:
            prior_item = next(
                (it for it in items if it.exploration_id == prior_frontier_id),
                None,
            )
            if (
                prior_item is not None
                and _max_relative_valid_gain_pct(frontier_item, prior_item) >= 10.0
            ):
                return True
    return False


def has_idle_proactive_infra_window(table: ExperimentLeaseTable) -> bool:
    """Return `True` when an idle Experimenter seat can run `proactive_frontier_infra` or fault repair.

    Purpose:
        Determine whether releasing/claiming units should wake an idle Experimenter seat for
        deterministic fault repair or concurrent frontier infrastructure/utilization auditing
        (without requiring all evaluation slots to be empty).
    Callers:
        `ExperimenterWorkerPool._step_run_experiment` (`RUN_EXPERIMENT` exit) and
        `ExperimentLeaseTable.claim_units`.
    Outputs & side effects:
        Pure read-only `bool`; zero mutations.
    Failure & rollback invariants:
        Returns `False` whenever `study_in_progress`, `proactive_infra_in_progress`, an exclusive
        `shared/` write drain is active, or LLM-managed queued work can be claimed.
    """
    if (
        table.maintenance.study_in_progress
        or table.maintenance.proactive_infra_in_progress
        or table.deterministic.is_draining_for_shared_write
    ):
        return False
    if table.deterministic.fault_reason is not None:
        return True
    if table.has_claimable_queued_experiment(llm_only=True):
        return False
    frontier = resolve_proactive_infra_frontier_item(table.workflow)
    if not table.maintenance.proactive_infra_ready:
        return frontier is not None
    if (
        frontier is None
        or frontier.exploration_id is None
        or frontier.exploration_id == table.maintenance.last_infra_frontier_id
    ):
        return False
    return should_wake_proactive_infra_on_frontier(
        table,
        frontier,
        None,
        prior_frontier_id=table.maintenance.last_infra_frontier_id,
    )


def _max_relative_valid_gain_pct(
    current_item: ExplorationItem,
    prior_item: ExplorationItem,
) -> float:
    """Compute maximum relative percentage improvement across shared canonical `valid` metrics."""
    prior_by_key = {
        (m.condition, m.metric, m.unit): float(m.value)
        for m in prior_item.measurements
        if m.status == "valid" and m.value is not None
    }
    best_pct = 0.0
    for row in current_item.measurements:
        if row.status != "valid" or row.value is None:
            continue
        ref = prior_by_key.get((row.condition, row.metric, row.unit))
        if ref is None or abs(ref) <= 1e-12:
            continue
        cur = float(row.value)
        gain = (
            ((cur - ref) / abs(ref)) * 100.0
            if row.direction == "higher"
            else ((ref - cur) / abs(ref)) * 100.0
        )
        if gain > best_pct:
            best_pct = gain
    return best_pct
