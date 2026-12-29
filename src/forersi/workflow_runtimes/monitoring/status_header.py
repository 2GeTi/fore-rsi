# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Audience-specific Screen-1 status header, blind-Checker header, and Stigmergy overview renderers.

Projects read-only snapshots (`telemetry_snapshot.py`) and multi-anchor frontier analysis
(`frontier_ledger.py`) into four audience-tailored factual briefings at zero LLM tokens:
  - `build_status_header(...)` for Watchdog and outer RSI supervision
  - `build_checker_header(...)` for zero-spend, zero-owner blind `Checker` turns
  - `build_session_overview(...)` for live `Coordinator` turns
  - `build_screen1_hot_index(...)` for `<= 3.4 KB` cross-seat frontier grounding
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage.summary import format_token_count, format_usd
from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object
from forersi.utils.prompt_renderer import (
    format_human_list,
    format_human_wake_reasons,
    summarize_wake_reasons_compact,
)
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes.evaluation import metrics as mc
from forersi.workflow_runtimes.evaluation.metrics import BASELINE_ID
from forersi.workflow_runtimes.evaluation.report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    summarize_evaluation_turnaround_telemetry,
    task_state,
)
from forersi.workflow_runtimes.exploration_pool.task_state import REFERENCE_LANDMARKS_FILENAME
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    SHARED_DIR_NAME,
    extract_target_profile_top_bottleneck,
    list_cached_corpus_entries,
)
from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
from forersi.workflow_runtimes.monitoring import budget_pacing as spend_mod
from forersi.workflow_runtimes.monitoring.activity_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.monitoring.frontier_ledger import (
    FrontierSummary,
    best_node_net_gain_vs_strongest_parent,
    build_unabsorbed_adoptable_nodes_line,
    extract_dead_end_triples,
    format_recent_promotions_clause,
    summarize_frontier_ledger,
)
from forersi.workflow_runtimes.monitoring.team_queueing import TeamQueueingSnapshot
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    EvaluationQueueSnapshot,
    SessionTelemetryContext,
    collect_session_telemetry_metrics,
    compute_session_team_queueing,
    inspect_member_read_cursor,
    load_session_telemetry_context,
    resolve_cache_subdirs,
    sample_session_pulses,
    summarize_evaluation_queue_backlog,
    summarize_full_evaluation_durations,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspaces import change_summary as ledger_mod

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "build_checker_header",
    "build_screen1_hot_index",
    "build_session_overview",
    "build_status_header",
]

_GENERIC_REF_CONTAINER_TOKENS = frozenset(
    {
        "cache",
        "repos",
        "literature",
        "cache/repos",
        "cache__repos",
        "cache/literature",
        "cache__literature",
        "arxiv.org",
        "arxiv.org/abs",
        "arxiv.org__abs",
        "arxiv.org/pdf",
        "arxiv.org__pdf",
        "github.com",
        "huggingface.co",
    }
)
_OVERSIGHT_ROLE_NAMES = frozenset({"coordinator", "watchdog", "auditor", "checker", "verifier"})


def build_checker_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    verification_workspaces: Mapping[str, Path] | None = None,
) -> str:
    """Render the spend-free, owner-free Screen-1 factual briefing for blind `Checker` turns.

    Called by `sidecar-checker`, `rsi-default`, and `forersi-maintain` blind review turns.
    Strictly sets `include_spend=False` so zero USD, token, owner, skill/knowledge mount,
    or cadence-policy lines leak into blind reviews, while appending `#0 -> #eid` cumulative
    workspace manifests and warm/hot-reload `warm_state_hygiene` reminders.
    """
    return build_status_header(
        session_directory,
        candidate_ids=candidate_ids,
        include_spend=False,
        verification_workspaces=verification_workspaces,
    )


def build_status_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    pulses: Sequence[MemberInFlightPulse] = (),
    wake_reasons: Sequence[str] = (),
    prior_expectation: Mapping[str, object] | None = None,
    first_lap_summary: Mapping[str, object] | None = None,
    network_reachability: str | None = None,
    principle_reanchor_paths: Sequence[str] = (),
    companion_session_directory: Path | None = None,
    review_tree_delta: Mapping[str, object] | None = None,
    already_reviewed_settled_ids: Sequence[str] | set[str] | frozenset[str] = (),
    incremental_watchdog_turn: bool = False,
    include_spend: bool = True,
    verification_workspaces: Mapping[str, Path] | None = None,
) -> str:
    """Render a single-source Screen-1 factual ledger from read-only session stores.

    Called by `sidecar-watchdog`, `rsi-default`, `workflow_check`, and `build_checker_header`.
    Returns formatted Markdown prose with zero disk writes; degrades gracefully when
    `explorations/lineage.sqlite3` cannot be read by surfacing a storage warning line.
    When `include_spend=False`, strips any caller-supplied `pulses` at entry so blind-review
    callers never leak spend, owner, or mounted skill details.

    Rendering flow:
        scrub pulses when include_spend=False --> load_session_telemetry_context (read-only)
          --> summarize_evaluation_queue_backlog + collect_session_telemetry_metrics
          --> summarize_frontier_ledger (when evaluation pool is active)
          --> assemble audience-gated sections:
              [include_spend=True]  global I/O ledger, runtime health pulse, eval pipeline,
                                    mounts, cadence, pulses
              [include_spend=False] spend-free state, #0->#eid cumulative manifest, warm hygiene note
          --> append inspected node deltas (1-line folded settled nodes on incremental turns)
    """
    pulses = pulses if include_spend else ()
    ctx = load_session_telemetry_context(
        session_directory, companion_session_directory=companion_session_directory
    )
    full_p50, _ = summarize_full_evaluation_durations(
        ctx.items, active_seconds=ctx.usage.active_seconds
    )
    queue_backlog = summarize_evaluation_queue_backlog(ctx)
    team_queueing = compute_session_team_queueing(ctx, queue_backlog=queue_backlog)
    metrics = collect_session_telemetry_metrics(
        ctx.session_dir,
        pulses=pulses,
        network_reachability=network_reachability,
        context=ctx,
        full_eval_p50=full_p50,
        queue_backlog=queue_backlog,
        team_queueing=team_queueing,
    )
    show_eval = ctx.uses_eval_pool
    if include_spend and not pulses:
        pulses = sample_session_pulses(ctx.session_dir, items=ctx.items)
    frontier = (
        summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=ctx.session_dir,
            latest_revision=ctx.latest_revision,
            max_inline_series=(16 if include_spend else 24),
        )
        if show_eval
        else FrontierSummary(rows=(), baselines_by_key={}, has_unmet_milestone=False)
    )

    wake_txt = f" Wake trigger: {format_human_wake_reasons(wake_reasons)}." if wake_reasons else ""
    hint = "raw code and `artifacts/`" if show_eval else "candidate modules and verification logs"
    lines = [
        f"Here is the live on-disk picture for session `{ctx.session_dir.name}` "
        f"(please open the {hint} directly before reading any author narrative).{wake_txt}"
    ]
    if include_spend:
        lines.append(_format_global_structural_io_ledger_line(ctx, metrics))
        if health_pulse := _build_runtime_health_pulse_line(ctx, pulses=pulses):
            lines.append(health_pulse)
    else:
        exec_eff = pool_mod.summarize_execution_efficiency(ctx.items) if show_eval else None
        eff_tail = (
            f"; launch modes: {exec_eff.format_summary(is_zh=False)}"
            if exec_eff is not None and exec_eff.total_runs > 0
            else ""
        )
        lines.append(
            f"- Session state: {int(ctx.usage.active_seconds or 0)}s active elapsed, "
            f"{len(ctx.mature_candidates)}/{len(ctx.settled_candidates)} settled candidate(s) "
            f"promoted{eff_tail}."
        )

    lines.extend(
        ledger_mod.build_screen1_footprint_lines(
            ctx.session_dir,
            ctx.pool,
            ctx.items,
            ctx.items_by_id,
            ctx.mature_candidates,
            candidate_ids=candidate_ids,
            pulses=pulses,
            review_tree_delta=review_tree_delta,
            incremental_watchdog_turn=incremental_watchdog_turn,
            verification_workspaces=verification_workspaces,
        )
    )
    if ctx.pool_read_error:
        lines.append(
            f"- Storage warning (`explorations/lineage.sqlite3`): read failed ({ctx.pool_read_error})."
        )
    if (disk_alert := _format_disk_waterline_warning(ctx.session_dir, metrics)) is not None:
        lines.append(disk_alert)
    if show_eval and include_spend:
        lines.extend(
            _build_eval_pipeline_lines(
                ctx,
                frontier=frontier,
                queue_backlog=queue_backlog,
                team_queueing=team_queueing,
                pulses=pulses,
            )
        )
    if ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)

    if prior_expectation:
        exp_txt = (
            str(prior_expectation.get("expected_delta_evidence") or "").strip() or "none recorded"
        )
        reason_txt = summarize_wake_reasons_compact(
            str(prior_expectation.get("prior_due_reason") or "").strip() or "initial"
        )
        pmap = (
            prev
            if isinstance(prev := prior_expectation.get("last_checkin_metrics"), Mapping)
            else {}
        )
        specs = (
            ("elapsed_seconds", "elapsed", "s"),
            ("nodes_total", "total nodes", ""),
            ("settled_nodes", "settled", ""),
            ("mature_non_baseline", "promoted mature", ""),
            ("cached_fulltext_papers", "unpacked papers", ""),
            ("cached_external_repos", "cloned repos", ""),
            ("compactions", "compactions", ""),
        )
        d_parts = [
            f"{lbl} {_coerce_int(metrics.get(k)) - _coerce_int(pmap.get(k)):+d}{s} "
            f"(now {_coerce_int(metrics.get(k))}{s})"
            for k, lbl, s in specs
        ]
        lines.append(
            f"- What changed since our last check-in (triggered earlier by {reason_txt}): "
            f"expected `{exp_txt}`; on-disk delta: {', '.join(d_parts)}."
        )

    lines.append(_format_research_and_anchors_line(ctx, metrics, include_spend=include_spend))
    if include_spend and (skill_diag := _build_skills_and_diagnostic_artifacts_line(ctx)):
        lines.append(skill_diag)
    if include_spend and (show_eval or any(it.exploration_id != BASELINE_ID for it in ctx.items)):
        lines.append(_format_synthesis_policy_line(ctx))

    if reanchor := [p.member for p in pulses if p.compactions_since_principle_read >= 1]:
        p_txt = (
            ", ".join(f"`{p}`" for p in principle_reanchor_paths)
            if principle_reanchor_paths
            else "the primary principle guides"
        )
        lines.append(
            f"- Compaction drift watch: {', '.join(f'`{m}`' for m in reanchor)} compacted "
            f"context without yet re-reading {p_txt}."
        )

    if first_lap_summary:
        rh = first_lap_summary.get("verification_horizon_sec")
        h_txt = (
            f"within {int(rh)}s"
            if isinstance(rh, int | float) and not isinstance(rh, bool) and int(rh) > 0
            else "on the next settled post-switch wave"
        )
        lines.append(
            f"- Active workflow-switch first-lap hypothesis: mounted "
            f"`{first_lap_summary.get('switched_workflow_dir', '')}` "
            f"targeting {first_lap_summary.get('target_mechanism', '')}; we expect "
            f"{first_lap_summary.get('expected_observable_delta', '')} {h_txt} "
            f"(falsified if {first_lap_summary.get('falsification_signal', '')}); "
            f"{first_lap_summary.get('slots_on_active_workflow', 0)} slot(s) currently run the "
            f"new workflow and {first_lap_summary.get('slots_pinned_to_legacy_workflow', 0)} "
            f"legacy slot(s) are still draining."
        )

    if show_eval:
        hdr = (
            "\nWhere the numbers stand against `#0` and external floors/targets:"
            if ctx.landmarks
            else "\nWhere the numbers stand against `#0` baseline:"
        )
        lines.extend([hdr, *frontier.rows])

    lines.extend(
        _build_inspected_nodes_lines(
            ctx,
            candidate_ids=candidate_ids,
            frontier=frontier,
            show_eval_pool=show_eval,
            include_spend=include_spend,
            pulses=pulses,
            already_reviewed_settled_ids=already_reviewed_settled_ids,
            incremental_watchdog_turn=incremental_watchdog_turn,
            verification_workspaces=verification_workspaces,
        )
    )
    if shared_diffs := ledger_mod.collect_session_shared_diff_lines(ctx.session_dir):
        lines.extend(["\nShared directory changes since baseline:", *shared_diffs])

    if pulses:
        cur_elapsed = (
            ctx.own_elapsed_seconds
            if ctx.own_elapsed_seconds > 0.0
            else float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
        )
        tot_cache = _coerce_int(metrics["cached_fulltext_papers"]) + _coerce_int(
            metrics["cached_external_repos"]
        )
        lines.append("\nLive in-flight worker activity:")
        for p in pulses:
            raw_started = (ctx.agent_states.get(p.member) or {}).get("turn_started_at_seconds")
            age_s = (
                max(0, int(cur_elapsed - float(raw_started)))
                if isinstance(raw_started, int | float) and not isinstance(raw_started, bool)
                else None
            )
            lines.append(_format_live_pulse_line(ctx, p, age_s, tot_cache))
    return "\n".join(lines)


def build_session_overview(
    workflow: TaskPoolWorkflow | Path,
    *,
    include_spend: bool = True,
) -> str:
    """Build a zero-LLM read-only live team and frontier status summary for `Coordinator` turns.

    Called by `coordinator_loop.py` and `TaskPoolWorkflow` operator/status hooks.
    Accepts either a live `TaskPoolWorkflow` instance or a session directory `Path`, reading
    strictly in read-only mode with zero disk mutations.
    """
    if isinstance(workflow, Path):
        sdir = workflow.expanduser().resolve()
        ctx = load_session_telemetry_context(sdir)
        builtin_kb_roots: tuple[Path, ...] = ()
    else:
        sdir = workflow.session_directory
        has_db = (
            sdir / pool_mod.EXPLORATIONS_DIR_NAME / pool_mod.EXPLORATION_DB_FILENAME
        ).is_file()
        items, progress = (
            workflow.exploration_pool.read_progress()
            if (not workflow.exploration_pool.read_only or has_db)
            else ([], pool_mod.SessionProgress())
        )
        ctx = load_session_telemetry_context(
            sdir,
            items=items,
            progress=progress,
            usage=workflow.cached_usage_summary,
            active_seconds=workflow.task.elapsed_seconds,
        )
        builtin_kb_roots = tuple(workflow.effective_knowledge_roots() or workflow.knowledge_dirs)

    queue_backlog = summarize_evaluation_queue_backlog(ctx)
    team_queueing = compute_session_team_queueing(ctx, queue_backlog=queue_backlog)
    metrics = collect_session_telemetry_metrics(
        sdir,
        context=ctx,
        queue_backlog=queue_backlog,
        team_queueing=team_queueing,
    )
    counts: dict[str, int] = {}
    retired: list[str] = []
    for it in ctx.items:
        counts[it.status] = counts.get(it.status, 0) + 1
        if it.status == "retired" and it.exploration_id != BASELINE_ID:
            reason = " ".join((it.branch_stop_reason or "falsified or retired").split())[:140]
            retired.append(f"- `#{it.exploration_id}` ({it.name}): {reason}")

    kb_n = len(KnowledgeStore(sdir, package_roots=builtin_kb_roots).list_session())
    pkg_txt = (
        f"; mounted knowledge: {', '.join(f'`{s}`' for s in ctx.session_knowledge_slugs)}"
        if ctx.session_knowledge_slugs
        else ""
    )
    counts_txt = (
        ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no nodes registered yet"
    )
    lines = [
        "Current session snapshot on disk:",
        _format_global_structural_io_ledger_line(ctx, metrics)
        if include_spend
        else f"- Runtime so far: {int(ctx.usage.active_seconds or 0)}s active elapsed.",
        f"- Exploration tree: {counts_txt}; {kb_n} session knowledge card(s){pkg_txt}; "
        f"{len(WatchdogReports(sdir).list())} Watchdog review(s) logged.",
    ]
    from forersi.agent_runtimes.account_profiles import (
        format_session_model_family_readiness_line,
    )

    default_harness_hint = (
        None
        if isinstance(workflow, Path)
        else (workflow.config.harness or workflow.default_agent_config.harness)
    )
    entry_model_hint = None if isinstance(workflow, Path) else workflow.config.entry_model
    if pool_health_line := format_session_model_family_readiness_line(
        sdir,
        default_harness=default_harness_hint,
        entry_model=entry_model_hint,
    ):
        lines.append(pool_health_line)

    show_eval_snap = ctx.uses_eval_pool
    snap_pulses = (
        sample_session_pulses(sdir, items=ctx.items) if include_spend and show_eval_snap else ()
    )
    frontier_snap = (
        summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=sdir,
            latest_revision=ctx.latest_revision,
            max_inline_series=16,
        )
        if show_eval_snap
        else FrontierSummary(rows=(), baselines_by_key={}, has_unmet_milestone=False)
    )
    if show_eval_snap:
        lines.append(_format_synthesis_policy_line(ctx))
        lines.extend(
            _build_eval_pipeline_lines(
                ctx,
                frontier=frontier_snap,
                queue_backlog=queue_backlog,
                team_queueing=team_queueing,
                pulses=snap_pulses,
            )
        )
    if include_spend and (skill_diag := _build_skills_and_diagnostic_artifacts_line(ctx)):
        lines.append(skill_diag)
    if (disk_alert := _format_disk_waterline_warning(sdir, metrics)) is not None:
        lines.append(disk_alert)

    live_auth = tuple(
        sorted({*getattr(workflow, "auth_required_harnesses", ()), *ctx.auth_required_harnesses})
    )
    live_qnotices: Sequence[Mapping[str, object]] = (
        tuple(workflow.agent_scheduler.quota_notices_snapshot())
        if not isinstance(workflow, Path)
        else ()
    ) or ctx.quota_notices
    lines.extend(
        _format_action_ownership_lines(
            ctx, live_auth, live_qnotices, task_state.read_task_stop(sdir)
        )
    )

    if show_eval_snap:
        hdr = (
            "\nCurrent scores against `#0` and external reference anchors:"
            if ctx.landmarks
            else "\nCurrent scores against `#0` baseline:"
        )
        lines.extend([hdr, *frontier_snap.rows])
    elif ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)

    agent_lines = []
    for m, e in ctx.agent_states.items():
        if e.get("role") == "Coordinator" or e.get("state") == "retired":
            continue
        sp, m_sk, m_kb = _resolve_member_mounts(ctx, m)
        mount_tag = _format_member_mount_clause(ctx, m_sk, m_kb, show_empty=True)
        perm_tag = _format_member_permission_tag(str(e.get("role") or ""))
        raw_ids = e.get("item_ids")
        items_txt = (
            ", ".join(f"`#{i}`" for i in raw_ids)
            if isinstance(raw_ids, list) and raw_ids
            else "none"
        )
        agent_lines.append(
            f"- `{m}` ({e.get('role')}"
            + (f", {perm_tag}" if perm_tag else "")
            + (f", specialty {sp!r}" if sp else "")
            + f"): `{e.get('state')}` at step `{e.get('step') or 'idle'}` "
            + f"(items: {items_txt}{mount_tag})"
        )
    if agent_lines:
        lines.extend(["\nLive team seats:", *agent_lines])
    if retired:
        lines.extend(["\nRecently falsified or retired branches:", *retired[-4:]])
    return "\n".join(lines)


def build_screen1_hot_index(
    session_directory: Path,
    *,
    max_bytes: int = 3_400,
    include_spend: bool = False,
) -> str:
    """Build a `<= 3.4 KB` Screen-1 Hot Index sharing global frontier vision across non-blind seats.

    Called by `handoffs/briefing.py` during Turn-1 briefings and seat rotations.
    Enforces a strict line-by-line UTF-8 byte ceiling (`max_bytes=3_400`) to protect KV-cache
    prefix stability while surfacing top frontier rows, bottleneck share, falsified dead-end
    triples, and cold disk archive pointers. Pure read-only inspection.
    """
    ctx = load_session_telemetry_context(session_directory)
    sh_root = ctx.session_dir / SHARED_DIR_NAME
    lines: list[str] = []
    if include_spend:
        lines.append(
            _format_global_structural_io_ledger_line(
                ctx, collect_session_telemetry_metrics(ctx.session_dir, context=ctx)
            )
        )

    if ctx.uses_eval_pool:
        frontier = summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=ctx.session_dir,
            latest_revision=ctx.latest_revision,
        )
        lines.extend(frow for frow in frontier.rows[:4] if not frow.startswith("  - "))
        if (
            promo := format_recent_promotions_clause(
                ctx.mature_candidates, ctx.items_by_id, frontier
            )
        ) and promo != "none yet":
            lines.append(f"- Latest mature net gains vs own strongest parent: {promo}.")
        if unabs := build_unabsorbed_adoptable_nodes_line(ctx.items):
            lines.append(unabs)

    top_sink = extract_target_profile_top_bottleneck(sh_root, max_chars=240)
    wf_name, _ = spend_mod.resolve_session_workflow_and_external_refs(
        ctx.session_dir, checkpoint_data=ctx.checkpoint_data
    )
    stagnant_n = pool_mod.compute_settled_since_primary_advance(
        ctx.items, landmarks=ctx.landmarks, workflow_name=wf_name
    )
    if top_sink:
        stag = (
            f" ({stagnant_n} settled node(s) since last primary advance)" if stagnant_n > 0 else ""
        )
        lines.append(f"- Top unclosed bottleneck share (`target_profile.md`){stag}: {top_sink}")
    elif stagnant_n > 0:
        lines.append(
            f"- Frontier momentum: {stagnant_n} settled node(s) since last primary advance."
        )

    if triples := extract_dead_end_triples(ctx.items, ctx.items_by_id, limit=5):
        lines.append(
            "- Verified falsified dead-end triples (mechanism | blocking premise | outcome):"
        )
        lines.extend(f"  {t}" for t in triples)

    kb_highlights = KnowledgeStore(ctx.session_dir).session_card_highlights(limit=4)
    if kb_highlights:
        resolved_session = ctx.session_dir.resolve()
        kb_bits: list[str] = []
        for card in kb_highlights:
            c_path = card["path"]
            assert isinstance(c_path, Path)
            rel_card = (
                c_path.relative_to(resolved_session).as_posix()
                if c_path.is_relative_to(resolved_session)
                else c_path.as_posix()
            )
            overrides = card["overrides_packages"]
            ovr_tag = (
                f" [overrides mounted {', '.join(overrides)}]"
                if isinstance(overrides, tuple) and overrides
                else ""
            )
            probe_p = card["probe_path"]
            probe_tag = (
                f" | probe `{probe_p.relative_to(resolved_session).as_posix() if probe_p.is_relative_to(resolved_session) else probe_p.as_posix()}`"
                if isinstance(probe_p, Path)
                else ""
            )
            kb_bits.append(f"`{rel_card}`{ovr_tag}{probe_tag}")
        lines.append(
            "- Published blind-verified session knowledge (supersedes pruned mounted cards): "
            + "; ".join(kb_bits)
        )

    pointer_specs = (
        (sh_root / "operator_intent.md", "shared/operator_intent.md"),
        (sh_root / CODEBASE_HOTSPOTS_FILENAME, f"shared/{CODEBASE_HOTSPOTS_FILENAME}"),
        (sh_root / "target_profile.md", "shared/target_profile.md"),
        (sh_root / "experiment_runbook.md", "shared/experiment_runbook.md"),
        (
            ctx.session_dir / pool_mod.EXPLORATIONS_DIR_NAME / mc.FRONTIER_BRIEF_FILENAME,
            f"{pool_mod.EXPLORATIONS_DIR_NAME}/{mc.FRONTIER_BRIEF_FILENAME}",
        ),
        (ctx.session_dir / "knowledge" / "index.md", "knowledge/index.md"),
    )
    disk_ptrs = [
        f"`{full_p}` ({fmt.split('(', 1)[-1]}"
        for full_p, rel_lbl in pointer_specs
        if full_p.is_file() and "(" in (fmt := _format_shared_doc(full_p, rel_lbl))
    ]
    if disk_ptrs:
        lines.append(
            "- Cold disk archives (open targeted sections on demand): " + ", ".join(disk_ptrs)
        )

    if max_bytes <= 0:
        return "\n".join(lines)
    kept: list[str] = []
    used = 0
    for ln in lines:
        cost = len(ln.encode("utf-8")) + (1 if kept else 0)
        if used + cost > max_bytes:
            break
        kept.append(ln)
        used += cost
    return "\n".join(kept)


# ------------------------------------------------------------------
# Audience-specific ledger, health pulse, pipeline, and inspected-node formatters
# ------------------------------------------------------------------


def _format_disk_waterline_warning(
    session_dir: Path,
    metrics: Mapping[str, int | float | str],
) -> str | None:
    """Return a concise Screen-1 disk warning line when host free space is below safe waterline."""
    severity = str(metrics.get("disk_waterline") or "ok").strip().lower()
    if severity not in ("low", "critical"):
        return None
    raw_free = metrics.get("disk_free_gib")
    free_gib = (
        float(raw_free)
        if isinstance(raw_free, int | float) and not isinstance(raw_free, bool)
        else -1.0
    )
    if free_gib < 0.0:
        return None
    return (
        f"- Disk space warning ({severity}): {free_gib:.2f} GiB free on `{session_dir}`; "
        "automatic low-waterline CoW workspace reclamation is active (always protecting `#0`, "
        "leading `mature` frontier nodes, active nodes, `workspace.patch`, and `record.md`)."
    )


def _format_global_structural_io_ledger_line(
    ctx: SessionTelemetryContext,
    metrics: Mapping[str, int | float | str],
) -> str:
    b, cu = ctx.eff_budget.budgets, ctx.eff_budget.combined_usage.total
    elapsed = int(metrics.get("elapsed_seconds") or 0)
    t_cap = f"/{b.time_budget:.0f}s" if b.time_budget else ""
    c_cap = f"/{format_usd(b.cost_budget)}" if b.cost_budget is not None else ""
    top_spent = sorted(
        ((nid, u.cost_usd) for nid, u in ctx.usage.by_node.items() if u.cost_usd > 0),
        key=lambda r: -r[1],
    )[:3]
    leader_tail = (
        f", top nodes {', '.join(f'`#{nid}` {format_usd(c)}' for nid, c in top_spent)}"
        if top_spent
        else ""
    )
    kb_share = float(metrics.get("knowledge_share_pct") or 0.0)
    kb_tail = f", knowledge {kb_share:.0f}%" if kb_share > 0.0 else ""
    zd_n = int(metrics.get("zero_diff_retired_nodes") or 0)
    zd_usd = float(metrics.get("zero_diff_retired_cost_usd") or 0.0)
    zd_tok = int(metrics.get("zero_diff_retired_tokens") or 0)
    zd_pct = float(metrics.get("zero_diff_retired_spend_share_pct") or 0.0)
    recent_win_s = int(metrics.get("recent_window_seconds") or 0)
    recent_win_lbl = (
        f"{max(1, round(recent_win_s / 60.0))}m" if recent_win_s >= 60 else f"{recent_win_s}s"
    )
    recent_zd_n = int(metrics.get("recent_zero_diff_retired_nodes") or 0)
    recent_settled_n = int(metrics.get("recent_settled_nodes") or 0)
    recent_zd_tail = (
        f"; recent {recent_win_lbl}: {recent_zd_n}/{recent_settled_n} settled"
        if recent_win_s >= 60 and recent_settled_n > 0 and recent_zd_n > 0
        else ""
    )
    zd_tail = (
        f", zero-diff retired {zd_n} node(s) {zd_pct:.0f}%/{format_usd(zd_usd)}"
        f" ({format_token_count(zd_tok)} tok{recent_zd_tail})"
        if zd_n > 0 and (zd_usd > 0.0 or zd_tok > 0)
        else (f", zero-diff retired {zd_n} node(s){recent_zd_tail}" if zd_n > 0 else "")
    )
    spend_clause = (
        f"{elapsed}s{t_cap}, {format_token_count(cu.total_tokens)} tok, "
        f"{format_usd(cu.cost_usd)}{c_cap} (in-node incl. `#0` {float(metrics.get('in_node_spend_share_pct') or 0.0):.0f}%/"
        f"{format_usd(float(metrics.get('in_node_cost_usd') or 0.0))} vs "
        f"off-node {float(metrics.get('off_node_spend_share_pct') or 0.0):.0f}%/"
        f"{format_usd(float(metrics.get('off_node_cost_usd') or 0.0))}, "
        f"oversight {float(metrics.get('oversight_share_pct') or 0.0):.0f}%{kb_tail}{zd_tail}{leader_tail})"
    )
    mature_n = int(metrics.get("mature_non_baseline") or 0)
    settled_n = int(metrics.get("settled_nodes") or 0)
    if ctx.uses_eval_pool:
        exec_eff = pool_mod.summarize_execution_efficiency(ctx.items)
        reuse_tail = f", {exec_eff.format_summary(is_zh=False)}" if exec_eff.total_runs > 0 else ""
        recent_hw_tail = (
            f" / recent {recent_win_lbl} busy {float(metrics.get('recent_eval_hardware_busy_pct') or 0.0):.0f}%/"
            f"idle {float(metrics.get('recent_eval_hardware_idle_pct') or 0.0):.0f}%"
            if recent_win_s >= 60
            else ""
        )
        hw_clause = (
            f"eval hardware busy {float(metrics.get('eval_hardware_busy_pct') or 0.0):.0f}%/"
            f"idle {float(metrics.get('eval_hardware_idle_pct') or 0.0):.0f}% cum{recent_hw_tail} "
            f"({int(metrics.get('experimenting_nodes') or 0)} running, "
            f"{int(metrics.get('queued_for_experiment_nodes') or 0)} queued across "
            f"{int(metrics.get('experiment_resource_units') or 0)} unit(s), "
            f"{int(metrics.get('formal_evaluations') or 0)} formal eval(s), "
            f"{mature_n}/{settled_n} promoted{reuse_tail})"
        )
    else:
        hw_clause = f"candidates {mature_n}/{settled_n} promoted"

    ext_clause = (
        f"external primary share {float(metrics.get('external_primary_grounding_pct') or 0.0):.0f}% "
        f"({int(metrics.get('externally_grounded_nodes') or 0)}/{int(metrics.get('non_baseline_candidates') or 0)} candidates, "
        f"{int(metrics.get('external_primary_read_seats') or 0)}/{int(metrics.get('worker_seats_total') or 0)} worker seat(s) opened cache)"
    )
    rot_clause = (
        f"seat rotations planned={int(metrics.get('planned_seat_rotations') or 0)}, "
        f"abnormal={int(metrics.get('abnormal_seat_rotations') or 0)} "
        f"(kick={int(metrics.get('kick_respawn_rotations') or 0)}, "
        f"unexpected={int(metrics.get('unexpected_seat_resets') or 0)})"
    )
    return f"- Global input-output structural ledger: {spend_clause}; {hw_clause}; {ext_clause}; {rot_clause}."


def _build_runtime_health_pulse_line(
    ctx: SessionTelemetryContext,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> str:
    """Render one compact runtime-health pulse covering cache cliffs, account-pool lag, and long Experimenter study."""
    clauses: list[str] = []

    # 1. KV-cache cliff / single-call large uncached cold read (active non-retired seats with >=2 calls).
    pulse_member_names = {p.member for p in pulses}
    retired_seats = {
        m
        for m, e in ctx.agent_states.items()
        if str(e.get("state") or "").strip().lower() in ("retired", "failed")
    }
    cliff_hits: list[tuple[int, str]] = []
    for member_usage in ctx.usage.members:
        trace = member_usage.active_prompt_trace
        if trace is None or trace.call_count < 2:
            continue
        seat = f"{member_usage.workgroup}/{member_usage.agent}"
        if seat in retired_seats:
            continue
        if ctx.agent_states and seat not in ctx.agent_states and seat not in pulse_member_names:
            continue
        latest_prompt = max(0, int(trace.latest_prompt_tokens))
        latest_ratio = trace.latest_cache_read_ratio
        samples = trace.cache_gap_samples
        uncached_now = (
            round(latest_prompt * (1.0 - latest_ratio))
            if latest_prompt > 0 and latest_ratio is not None
            else 0
        )
        steep_drop = (
            len(samples) >= 2
            and samples[-1].prompt_tokens >= 32_000
            and samples[-1].cache_read_ratio < 0.45
            and (samples[-2].cache_read_ratio - samples[-1].cache_read_ratio) >= 0.40
        )
        if (
            uncached_now >= 40_000 and latest_ratio is not None and latest_ratio < 0.45
        ) or steep_drop:
            gap_clause = (
                f", gap {round(samples[-1].idle_gap_seconds)}s"
                if samples and samples[-1].idle_gap_seconds >= 1.0
                else ""
            )
            eff_uncached = (
                uncached_now
                if uncached_now > 0
                else round(samples[-1].prompt_tokens * (1.0 - samples[-1].cache_read_ratio))
            )
            eff_ratio = latest_ratio if latest_ratio is not None else samples[-1].cache_read_ratio
            cliff_hits.append(
                (
                    eff_uncached,
                    f"`{seat}` {format_token_count(eff_uncached)} uncached "
                    f"(hit {eff_ratio * 100.0:.0f}%{gap_clause})",
                )
            )
    hit_rate = ctx.usage.total.cache_hit_rate
    if cliff_hits:
        cliff_hits.sort(key=lambda row: -row[0])
        top_cliffs = ", ".join(desc for _, desc in cliff_hits[:3])
        more_c = f" +{len(cliff_hits) - 3}" if len(cliff_hits) > 3 else ""
        sess_hit = f"session {hit_rate * 100.0:.0f}%; " if hit_rate is not None else ""
        clauses.append(f"cache cliff ({sess_hit}{top_cliffs}{more_c})")
    elif hit_rate is not None and ctx.usage.total.total_input_tokens >= 20_000:
        clauses.append(f"cache hit {hit_rate * 100.0:.0f}%")

    # 2. Account-pool lag / quota pressure (scoped strictly to active session harnesses & models).
    pool_alerts: list[str] = []
    exh_seats = [
        m for m, e in ctx.agent_states.items() if str(e.get("state") or "") == "quota_exhausted"
    ]
    if exh_seats:
        pool_alerts.append(f"{len(exh_seats)} seat(s) quota-exhausted")
    if ctx.auth_required_harnesses:
        pool_alerts.append(
            "auth required on " + ", ".join(f"`{h}`" for h in ctx.auth_required_harnesses[:3])
        )
    if ctx.quota_notices:
        q_tags: list[str] = []
        for qn in ctx.quota_notices[:3]:
            hk = str(qn.get("harness") or "provider").strip()
            eta = str(qn.get("reset_hint") or "").strip()
            q_tags.append(f"`{hk}`" + (f" (resets {eta})" if eta else ""))
        pool_alerts.append("quota pressure " + ", ".join(q_tags))
    used_harnesses: set[str] = {
        str(e.get("harness") or "").strip().lower()
        for e in ctx.agent_states.values()
        if str(e.get("harness") or "").strip()
    } | {h.strip().lower() for h in ctx.usage.by_harness if h.strip()}
    for qn in ctx.quota_notices:
        if hk := str(qn.get("harness") or "").strip().lower():
            used_harnesses.add(hk)
    team_cfg = (
        ctx.task_submission.get("agent_team") if isinstance(ctx.task_submission, Mapping) else None
    )
    roles_cfg = team_cfg.get("roles") if isinstance(team_cfg, Mapping) else None
    if isinstance(roles_cfg, Mapping):
        for allocs in roles_cfg.values():
            if isinstance(allocs, list):
                for alloc in allocs:
                    if isinstance(alloc, Mapping) and (
                        ah := str(alloc.get("harness") or "").strip().lower()
                    ):
                        used_harnesses.add(ah)
    if used_harnesses:
        with suppress(Exception):
            from forersi.agent_runtimes.account_profiles import (
                summarize_session_oauth_pool_health,
            )

            live_member_rows = tuple(ctx.agent_states.values())
            degraded_fams: list[str] = []
            seen_harnesses: set[str] = set()
            for raw_h in sorted(used_harnesses):
                norm_h = "antigravity" if raw_h == "agy" else raw_h
                if norm_h in seen_harnesses:
                    continue
                seen_harnesses.add(norm_h)
                health = summarize_session_oauth_pool_health(
                    norm_h,
                    ctx.session_dir,
                    members=live_member_rows,
                )
                if health.enabled_count <= 0:
                    continue
                short_h = "agy" if health.harness == "antigravity" else health.harness
                if health.family_pools:
                    for fam in health.family_pools:
                        if fam.enabled_count > 0 and (
                            fam.healthy_count == 0 or fam.healthy_count * 2 <= fam.enabled_count
                        ):
                            eta_txt = (
                                f" (resets {fam.earliest_reset_eta})"
                                if fam.earliest_reset_eta
                                else ""
                            )
                            degraded_fams.append(
                                f"`{short_h}` {fam.family} {fam.healthy_count}/{fam.enabled_count}{eta_txt}"
                            )
                elif health.healthy_count == 0 or health.healthy_count * 2 <= health.enabled_count:
                    eta_txt = (
                        f" (resets {health.earliest_reset_eta})"
                        if health.earliest_reset_eta
                        else ""
                    )
                    degraded_fams.append(
                        f"`{short_h}` {health.healthy_count}/{health.enabled_count}{eta_txt}"
                    )
            if degraded_fams:
                pool_alerts.append("pool lag: " + ", ".join(degraded_fams[:3]))
    if pool_alerts:
        clauses.append("account pool: " + "; ".join(pool_alerts))

    # 3. Long-running Experimenter study / unleased profiling turns (strictly current-turn signals).
    cur_elapsed = (
        ctx.own_elapsed_seconds
        if ctx.own_elapsed_seconds > 0.0
        else float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    )
    pulse_by_member = {p.member: p for p in pulses}
    exp_study_alerts: list[str] = []
    seen_exp_members: set[str] = set()
    for p in pulses:
        if (p.role or "").strip() != "Experimenter" or p.state != "running":
            continue
        seen_exp_members.add(p.member)
        step_low = (p.step or "").strip().lower()
        raw_ts = (
            p.turn_started_at_seconds
            if p.turn_started_at_seconds is not None
            else (ctx.agent_states.get(p.member) or {}).get("turn_started_at_seconds")
        )
        age_s = (
            max(0, round(cur_elapsed - float(raw_ts)))
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
            else None
        )
        is_study = "study" in step_low or "prepare" in step_low or "calibrate" in step_low
        if is_study and ((age_s is not None and age_s >= 180) or p.turn_tool_calls >= 15):
            age_part = f" {_format_brief_node_seconds(age_s)}" if age_s is not None else ""
            exp_study_alerts.append(
                f"`{p.member}` on `{p.step}`{age_part} ({p.turn_tool_calls} turn tools)"
            )
        elif (
            not p.leased_units
            and step_low not in ("await_queue", "await_experiment")
            and age_s is not None
            and age_s >= 300
        ):
            exp_study_alerts.append(
                f"`{p.member}` unleased on `{p.step}` {_format_brief_node_seconds(age_s)} "
                f"({p.turn_tool_calls} turn tools)"
            )
    for m_key, entry in ctx.agent_states.items():
        if (
            m_key in seen_exp_members
            or m_key in pulse_by_member
            or entry.get("role") != "Experimenter"
            or entry.get("state") != "running"
        ):
            continue
        step_name = str(entry.get("step") or "").strip()
        step_low = step_name.lower()
        raw_ts = entry.get("turn_started_at_seconds")
        age_s = (
            max(0, round(cur_elapsed - float(raw_ts)))
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
            else None
        )
        if (
            ("study" in step_low or "prepare" in step_low or "calibrate" in step_low)
            and age_s is not None
            and age_s >= 180
        ):
            exp_study_alerts.append(
                f"`{m_key}` on `{step_name}` {_format_brief_node_seconds(age_s)}"
            )
    if exp_study_alerts:
        clauses.append("Experimenter setup/study: " + ", ".join(exp_study_alerts[:2]))

    if not clauses:
        return ""
    return f"- Runtime health pulse: {'; '.join(clauses)}."


def _format_research_and_anchors_line(
    ctx: SessionTelemetryContext,
    metrics: Mapping[str, int | float | str],
    *,
    include_spend: bool,
) -> str:
    sh_root = ctx.session_dir / SHARED_DIR_NAME
    stub_n = _coerce_int(metrics.get("cached_literature_stubs"))
    stub_tail = (
        f" (plus {stub_n} abstract/landing HTML stub(s) excluded from full-text count)"
        if stub_n > 0
        else ""
    )
    cache_txt = (
        f"{metrics['cached_fulltext_papers']} unpacked full-text paper(s) in `cache/literature/`"
        f"{stub_tail}, "
        f"{metrics['cached_external_repos']} cloned external repo(s) in `cache/repos/`"
        f"{_format_cache_recency_clause(ctx)}"
    )
    extras = [_format_shared_doc(sh_root / "operator_intent.md", "shared/operator_intent.md")]
    if ctx.uses_eval_pool:
        extras.append(
            _format_shared_doc(
                sh_root / "target_profile.md", "shared/target_profile.md", "not written yet"
            )
        )
        for doc_name in ("experiment_runbook.md", CODEBASE_HOTSPOTS_FILENAME):
            if (sh_root / doc_name).is_file():
                extras.append(_format_shared_doc(sh_root / doc_name, f"shared/{doc_name}"))
        if ctx.landmarks:
            src = (
                "task + `shared/reference_landmarks.json`"
                if (sh_root / REFERENCE_LANDMARKS_FILENAME).is_file()
                else "task requirements"
            )
            extras.append(f"{len(ctx.landmarks)} external anchor(s) ({src})")
    if include_spend:
        if ctx.session_skill_slugs:
            extras.append("skills: " + ", ".join(f"`{s}`" for s in ctx.session_skill_slugs))
        if ctx.session_knowledge_articles_count or ctx.available_knowledge_articles_count:
            extras.append(
                f"knowledge cards: {ctx.session_knowledge_articles_count} session / "
                f"{ctx.available_knowledge_articles_count} mounted"
            )
        if ctx.custom_shared_artifacts:
            shown = ", ".join(f"`shared/{r}`" for r in ctx.custom_shared_artifacts[:4])
            more = (
                f" (+{len(ctx.custom_shared_artifacts) - 4})"
                if len(ctx.custom_shared_artifacts) > 4
                else ""
            )
            extras.append(f"diagnostics: {shown}{more}")
    return (
        f"- Primary research and shared anchors (network is `{metrics['network_reachability']}`): "
        f"{metrics['study_rounds']} study round(s) completed, {cache_txt}, {', '.join(extras)}."
    )


def _format_evaluation_queue_line(
    ctx: SessionTelemetryContext,
    q_snap: EvaluationQueueSnapshot,
) -> str:
    if (
        not q_snap.queue_rows
        and not q_snap.experimenting_ids
        and not q_snap.standby_wave_ids
        and q_snap.total_units <= 0
        and not (q_snap.det_fault_text or q_snap.has_det_contract)
    ):
        return ""

    superseded = pool_mod.map_superseded_parents(ctx.items) if q_snap.queue_rows else {}
    tags = [
        f"`#{row.item_id}` [{row.tier}, rung={row.evaluation_mode}"
        f"{f', {row.required_units}u' if row.required_units > 1 else ''}"
        f"{f', waiting {row.wait_seconds}s' if row.wait_seconds is not None else ''}"
        f"{', deferred' if row.deferred else ''}"
        f"{f', {superseded[row.item_id]}' if row.item_id in superseded else ''}]"
        for row in q_snap.queue_rows[:8]
    ]
    if len(q_snap.queue_rows) > 8:
        tags.append(f"+{len(q_snap.queue_rows) - 8} more")
    q_txt = (
        f"{len(q_snap.queue_rows)} queued ({', '.join(tags)})" if q_snap.queue_rows else "0 queued"
    )
    run_txt = (
        f"{len(q_snap.experimenting_ids)} running ({', '.join(f'`#{e}`' for e in q_snap.experimenting_ids)})"
        if q_snap.experimenting_ids
        else "0 running"
    )
    if q_snap.standby_wave_ids:
        run_txt += (
            f", {len(q_snap.standby_wave_ids)} wave-standby "
            f"({', '.join(f'`#{e}`' for e in q_snap.standby_wave_ids)})"
        )
    unit_txt = (
        f"{q_snap.free_units}/{q_snap.total_units} unit(s) free"
        if q_snap.total_units > 0
        else "units unconfigured"
    )
    extras: list[str] = []
    if q_snap.det_fault_text:
        extras.append(f"0-token evaluator escalated ({q_snap.det_fault_text})")
    elif q_snap.has_det_contract:
        extras.append("0-token EvaluationLadder contract active")
    if q_snap.fit_non_deferred_count > 0 and q_snap.free_units > 0:
        gap_lbl = f" for {q_snap.idle_gap_seconds}s" if q_snap.idle_gap_seconds > 0 else ""
        extras.append(
            f"idle window: {q_snap.free_units} free unit(s){gap_lbl} with "
            f"{q_snap.fit_non_deferred_count} runnable item(s) waiting"
        )
    if q_snap.estimated_drain_seconds > 0:
        extras.append(f"est. drain ~{q_snap.estimated_drain_seconds}s")
    tail = f"; {'; '.join(extras)}" if extras else ""
    return f"- EvaluationLadder queue & hardware pipeline: {q_txt}; {run_txt}; {unit_txt}{tail}."


def _format_synthesis_policy_line(ctx: SessionTelemetryContext) -> str:
    pol = ctx.exploration_policy
    cadence_txt = pool_mod.format_synthesis_cadence_summary(
        ctx.items,
        max_inflight_merges=pol.max_inflight_syntheses,
        min_non_merge_spacing=pol.min_non_merge_nodes_between_syntheses,
    )
    ovr = " (override active)" if pol.has_overrides else ""
    cur_txt = (
        f"every `{pol.knowledge_curation_interval}` nodes"
        if pol.knowledge_curation_interval > 0
        else "`0` (off)"
    )
    refl_txt = (
        f"every `{pol.watchdog_reflection_interval}` check-ins"
        if pol.watchdog_reflection_interval > 0
        else "`0` (off)"
    )
    return (
        f"- Cadence policy{ovr}: {cadence_txt}; impasse restudy `{pol.impasse_restudy_streak}`; "
        f"knowledge curation {cur_txt}; Watchdog reflection {refl_txt}."
    )


def _build_eval_pipeline_lines(
    ctx: SessionTelemetryContext,
    *,
    frontier: FrontierSummary,
    queue_backlog: EvaluationQueueSnapshot,
    team_queueing: TeamQueueingSnapshot | None = None,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> list[str]:
    q_line = _format_evaluation_queue_line(ctx, queue_backlog)
    queueing_line = (
        team_queueing or compute_session_team_queueing(ctx, queue_backlog=queue_backlog)
    ).format_ledger_line()
    idle_grind_line = _build_idle_hardware_explorer_grind_line(
        ctx,
        queue_backlog=queue_backlog,
        frontier=frontier,
        pulses=pulses,
    )
    turnaround = summarize_evaluation_turnaround_telemetry(
        ctx.items, oldest_queued_wait_seconds=queue_backlog.oldest_wait_seconds
    )
    cur_elapsed = float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    longitudinal = mc.summarize_longitudinal_expectation_calibration(
        ctx.items,
        ctx.items_by_id,
        frontier.baselines_by_key,
        hardware_leases=ctx.hardware_leases,
        now_epoch=time.time(),
        active_elapsed_seconds=cur_elapsed if cur_elapsed > 0.0 else None,
    )
    return [
        ln
        for ln in (
            q_line,
            queueing_line,
            idle_grind_line,
            f"- Evaluation turnaround economics: {turnaround}." if turnaround else "",
            _build_node_velocity_and_token_roi_line(ctx, frontier=frontier),
            _build_inflight_expected_ambition_line(ctx, frontier=frontier),
            f"- Expectation vs actual calibration: {longitudinal}." if longitudinal else "",
            build_unabsorbed_adoptable_nodes_line(ctx.items),
        )
        if ln
    ]


def _build_idle_hardware_explorer_grind_line(
    ctx: SessionTelemetryContext,
    *,
    queue_backlog: EvaluationQueueSnapshot,
    frontier: FrontierSummary,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> str:
    """Surface free evaluation units with an empty queue alongside per-Explorer step pacing."""
    total_u = queue_backlog.total_units
    free_u = queue_backlog.free_units
    if total_u <= 0 or free_u <= 0 or queue_backlog.non_deferred_queued_nodes > 0:
        return ""

    cur_elapsed = (
        ctx.own_elapsed_seconds
        if ctx.own_elapsed_seconds > 0.0
        else float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    )
    pulse_by_member = {p.member: p for p in pulses}
    explorer_rows: list[str] = []
    flagged_grind = False

    member_order: list[str] = []
    for p in pulses:
        if (p.role or "").strip() == "Explorer" and p.state == "running":
            member_order.append(p.member)
    for m_key, m_entry in ctx.agent_states.items():
        if (
            m_key not in member_order
            and m_entry.get("role") == "Explorer"
            and m_entry.get("state") == "running"
        ):
            member_order.append(m_key)
    if not member_order:
        return ""

    for m_key in member_order:
        p = pulse_by_member.get(m_key)
        st_entry = ctx.agent_states.get(m_key, {})
        step_name = (p.step if p and p.step else str(st_entry.get("step") or "active_turn")).strip()
        raw_ts = (
            p.turn_started_at_seconds
            if (p is not None and p.turn_started_at_seconds is not None)
            else st_entry.get("turn_started_at_seconds")
        )
        step_age = (
            max(0, round(cur_elapsed - float(raw_ts)))
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
            else None
        )
        raw_ids = (
            list(p.item_ids)
            if p is not None and p.item_ids
            else (
                [str(x).strip() for x in ids if str(x).strip()]
                if isinstance(ids := st_entry.get("item_ids"), list)
                else []
            )
        )
        bound_id = raw_ids[0] if raw_ids else ""
        bound_item = ctx.items_by_id.get(bound_id) if bound_id else None
        exp_clause = "unbound direction selection"
        if bound_item is not None:
            exp_txt = mc.format_declared_expected_vs_parents(
                bound_item,
                ctx.items_by_id,
                frontier.baselines_by_key,
                evaluation_mode=_resolve_inflight_item_eval_mode(ctx, bound_id),
                include_role_tag=False,
            )
            exp_clause = f"`#{bound_id}`, expected {exp_txt}" if exp_txt else f"`#{bound_id}`"
        elif bound_id:
            exp_clause = f"`#{bound_id}`"

        age_txt = (
            f"step elapsed {_format_brief_node_seconds(step_age)}"
            if step_age is not None
            else "running"
        )
        if p is not None:
            slice_denom = max(p.turn_read_calls, p.turn_file_slice_reads)
            slice_pct = (
                round(100.0 * p.turn_micro_slice_reads / slice_denom) if slice_denom > 0 else 0
            )
            if (
                (step_age is not None and step_age >= 600)
                or p.turn_tool_calls >= 24
                or p.turn_micro_slice_reads >= 8
            ):
                flagged_grind = True
            explorer_rows.append(
                f"`{m_key}` on `{step_name}` ({exp_clause}; {age_txt}, "
                f"{p.turn_tool_calls} turn tool call(s), "
                f"<=120L micro-slices {p.turn_micro_slice_reads}/{slice_denom} [{slice_pct}%], "
                f"probes/execs={p.turn_exec_calls}, "
                f"{format_token_count(p.active_tokens)} tok / {format_usd(p.active_cost_usd)})"
            )
        else:
            if step_age is not None and step_age >= 600:
                flagged_grind = True
            explorer_rows.append(f"`{m_key}` on `{step_name}` ({exp_clause}; {age_txt})")

    idle_empty_s = queue_backlog.idle_empty_queue_seconds
    if free_u == total_u and idle_empty_s > 0:
        cap_txt = (
            f"{free_u}/{total_u} evaluation unit(s) free with 0 queued runs "
            f"(100% of hardware idle for {_format_brief_node_seconds(idle_empty_s)})"
        )
    else:
        cap_txt = f"{free_u}/{total_u} evaluation unit(s) free with 0 queued runs"
    alert_tag = (
        "IDLE EVALUATION CAPACITY & LONG-TURN GRIND ALERT"
        if (flagged_grind or (free_u == total_u and idle_empty_s >= 600))
        else "Idle evaluation capacity & in-flight Explorer step pacing"
    )
    return f"- {alert_tag}: {cap_txt}; active Explorer seat(s): {'; '.join(explorer_rows)}."


def _build_node_velocity_and_token_roi_line(
    ctx: SessionTelemetryContext, *, frontier: FrontierSummary
) -> str:
    ordered = [
        it
        for _, it in sorted(
            enumerate(ctx.items), key=lambda e: pool_mod.item_settlement_order_key(e[0], e[1])
        )
        if it.exploration_id not in (None, BASELINE_ID) and it.reused_from is None
    ]
    settled_emp = [
        it
        for it in ordered
        if it.status in ("mature", "retired") and not pool_mod.is_unprobed_draft_retirement(it)
    ]
    active = [it for it in ordered if it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES]
    if not settled_emp and not active:
        return ""

    clauses: list[str] = []
    durs = [
        float(d)
        for it in settled_emp
        if (d := it.node_duration_seconds(ctx.usage.active_seconds)) is not None and d > 0
    ]
    settled_p50 = float(median(durs)) if durs else 0.0
    if durs:
        clauses.append(
            f"p50 `{_format_brief_node_seconds(settled_p50)}` across {len(durs)} empirical node(s)"
        )
    recent_entries: list[str] = []
    for it in settled_emp[-4:]:
        eid = it.exploration_id or "?"
        nu = ctx.usage.by_node.get(eid)
        dur_val = it.node_duration_seconds(ctx.usage.active_seconds) or 0.0
        pct, plbl = best_node_net_gain_vs_strongest_parent(it, ctx.items_by_id, frontier)
        gain_tag = (
            f"{mc.format_improvement_percent(pct)} vs {plbl}"
            if pct is not None
            else (
                "stepping-stone"
                if it.status == "mature" and not it.adopted_conditions
                else "no gain"
            )
        )
        cost_tag = (
            f"{format_usd(nu.cost_usd)}/{format_token_count(nu.total_tokens)} tok"
            if nu is not None and (nu.cost_usd > 0 or nu.total_tokens > 0)
            else "0 tok"
        )
        recent_entries.append(
            f"`#{eid}` (`{it.status}`, {_format_brief_node_seconds(dur_val)}, {cost_tag} -> {gain_tag})"
        )
    if recent_entries:
        clauses.append("recent ROI: " + ", ".join(recent_entries))

    drag_floor_s = max(settled_p50 * 1.25, 900.0) if settled_p50 > 0 else 1800.0
    drags: list[str] = []
    for it in active:
        if it.status != "exploring" or it.measurements or it.prior_stage_evaluations:
            continue
        eid = it.exploration_id or ""
        dur_f = float(it.node_duration_seconds(ctx.usage.active_seconds) or 0.0)
        nu = ctx.usage.by_node.get(eid)
        toks = nu.total_tokens if nu is not None else 0
        if dur_f >= drag_floor_s or toks >= 250_000:
            drags.append(
                f"`#{eid}` ({_format_brief_node_seconds(dur_f)}, {format_token_count(toks)} tok, 0 evals)"
            )
    if drags:
        clauses.append("high-burn unqueued: " + ", ".join(drags[:3]))
    return f"- Node velocity & ROI: {'; '.join(clauses)}." if clauses else ""


def _resolve_inflight_item_eval_mode(ctx: SessionTelemetryContext, eid: str) -> str:
    for rows in (ctx.hardware_leases, ctx.ordered_queued_experiments):
        for row in rows:
            if str(row.get("item_id") or row.get("exploration_id") or "").strip() == eid and (
                mode := str(row.get("evaluation_mode") or "").strip()
            ):
                return mode
    return ""


def _build_inflight_expected_ambition_line(
    ctx: SessionTelemetryContext, *, frontier: FrontierSummary
) -> str:
    active = [
        it
        for it in ctx.items
        if it.exploration_id not in (None, BASELINE_ID)
        and it.status in ("exploring", "queued_for_experiment", "experimenting")
    ]
    if not active:
        return ""
    entries = [
        f"`#{eid}` [{it.status}{f', rung={mode}' if mode else ''}, "
        f"parents={'+'.join(f'#{p}' for p in it.parent_exploration_ids) or '#0'}: "
        f"{mc.format_declared_expected_vs_parents(it, ctx.items_by_id, frontier.baselines_by_key, evaluation_mode=mode, include_role_tag=True)}]"
        for it in active[:8]
        for eid in (it.exploration_id or "?",)
        for mode in (_resolve_inflight_item_eval_mode(ctx, eid),)
    ]
    if len(active) > 8:
        entries.append(f"+{len(active) - 8} more")
    return f"- In-flight expected-gain ambition (vs strongest parent): {'; '.join(entries)}."


def _format_live_pulse_line(
    ctx: SessionTelemetryContext,
    p: MemberInFlightPulse,
    age_s: int | None,
    total_cached_entries: int,
) -> str:
    its = ", ".join(f"`#{i}`" for i in p.item_ids) if p.item_ids else "none"
    p_spec, p_skills, p_kbs = _resolve_member_mounts(ctx, p.member, pulse=p)
    spec_txt = f"; specialty {p_spec!r}" if p_spec else ""
    perm_tag = _format_member_permission_tag(p.role or "")
    perm_txt = f"; {perm_tag}" if perm_tag else ""
    mount_txt = _format_member_mount_clause(
        ctx, p_skills, p_kbs, sep="; ", prefix_mounted=True, show_empty=True
    )
    age_txt = f"{age_s}s in turn, " if age_s is not None else ""
    silent_txt = (
        f", silent streak {p.silent_tool_step_streak}" if p.silent_tool_step_streak >= 3 else ""
    )
    gen_txt = _format_pulse_genuine_use_clause(
        ctx,
        p,
        mounted_skills=p_skills,
        total_cached_entries=total_cached_entries,
    )
    lease_txt = (
        f", units={len(p.running_leased_units)} running/{len(p.idle_leased_units)} idle"
        if p.leased_units
        else ""
    )
    tx = f"; transcript=`{p.transcript_path}`" if p.transcript_path else ""
    return (
        f"- `{p.member}` `{p.state}` on `{p.step}` (items: {its}{perm_txt}{spec_txt}{mount_txt}): "
        f"{age_txt}turn tools={p.turn_tool_calls} (r={p.turn_read_calls}/w={p.turn_write_calls}/x={p.turn_exec_calls}), "
        f"total tools={p.tool_calls_total}/{p.call_count} calls{silent_txt}, "
        f"{format_token_count(p.active_tokens)} active tok ({format_usd(p.active_cost_usd)}), "
        f"{p.compaction_events} compaction(s), err_streak={p.consecutive_tool_error_streak}{gen_txt}{lease_txt}, "
        f"diff +{p.workspace_added_lines}/-{p.workspace_deleted_lines} ({p.workspace_files_changed} files){tx}."
    )


def _resolve_member_mounts(
    ctx: SessionTelemetryContext,
    member_key: str,
    *,
    pulse: MemberInFlightPulse | None = None,
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    clean_key = member_key.strip()
    entry = ctx.agent_states.get(clean_key)
    if entry is None and clean_key:
        short = clean_key.rsplit("/", 1)[-1]
        entry = next(
            (e for k, e in ctx.agent_states.items() if k.rsplit("/", 1)[-1] == short), None
        )
    spec = (
        pulse.specialty
        if (pulse is not None and pulse.specialty)
        else (
            raw_sp.strip()
            if entry is not None
            and isinstance(raw_sp := entry.get("specialty"), str)
            and raw_sp.strip()
            else None
        )
    )
    role_val = (pulse.role if pulse is not None and pulse.role else None) or (
        str(entry.get("role") or "") if entry is not None else ""
    )

    def resolve_mount(
        p_items: tuple[str, ...], key: str, defaults: tuple[str, ...]
    ) -> tuple[str, ...]:
        if p_items:
            return p_items
        if entry is not None and key in entry and isinstance(raw := entry.get(key), list):
            return tuple(str(x).strip() for x in raw if str(x).strip())
        return () if role_val == "Checker" else defaults

    return (
        spec,
        resolve_mount(pulse.mounted_skills if pulse else (), "skills", ctx.session_skill_slugs),
        resolve_mount(
            pulse.mounted_knowledge if pulse else (), "knowledge", ctx.session_knowledge_slugs
        ),
    )


def _build_node_genuine_grounding_line(
    ctx: SessionTelemetryContext,
    item: ExplorationItem,
    *,
    owner_member: str,
    bound_pulse: MemberInFlightPulse | None,
) -> str:
    src = bound_pulse if bound_pulse is not None else inspect_member_read_cursor(ctx, owner_member)
    clauses: list[str] = []
    if item.external_refs:
        lit_dir, repos_dir = resolve_cache_subdirs(ctx.session_dir)
        disk_names = [
            p.name.lower()
            for root in (lit_dir, repos_dir)
            if root.is_dir()
            for p in _safe_iterdir(root)
            if not p.name.startswith(".")
        ]
        cache_reads = src.cache_sources_read if src else ()
        read_set = {c.lower() for c in cache_reads} | {
            c.split("/", 1)[-1].lower() for c in cache_reads
        }
        fetch_set = {f.lower() for f in (src.fetched_external_tokens if src else ())}
        opened, cached_unopened, unverified = [], [], []
        for ref in item.external_refs[:6]:
            toks = [
                t
                for raw in mc.build_reference_match_tokens(ref)
                if (t := raw.strip().lower()) and t not in _GENERIC_REF_CONTAINER_TOKENS
            ]
            raw_low = ref.strip().lower()
            if toks and any(any(t == entry or t in entry for entry in read_set) for t in toks):
                opened.append(ref)
            elif toks and any(any(t == dn or t in dn for dn in disk_names) for t in toks):
                cached_unopened.append(ref)
            elif src is not None and not (
                (toks and any(any(t == ft or t in ft for ft in fetch_set) for t in toks))
                or (raw_low and any(raw_low in ft for ft in fetch_set))
            ):
                unverified.append(ref)
            else:
                opened.append(ref)
        ref_bits = [f"{len(item.external_refs)} declared"]
        if opened:
            ref_bits.append("opened: " + ", ".join(f"`{r}`" for r in opened[:3]))
        if cached_unopened:
            ref_bits.append(
                "in `cache/` without owner read: "
                + ", ".join(f"`{r}`" for r in cached_unopened[:3])
            )
        if unverified:
            ref_bits.append("unverified: " + ", ".join(f"`{r}`" for r in unverified[:3]))
        clauses.append(f"`external_refs` ({'; '.join(ref_bits)})")
    if src is not None:
        if src.knowledge_articles_read:
            clauses.append(
                "opened `knowledge/`: "
                + ", ".join(f"`{k}`" for k in src.knowledge_articles_read[:3])
            )
        elif ctx.available_knowledge_articles_count > 0:
            clauses.append(f"opened 0/{ctx.available_knowledge_articles_count} `knowledge/` cards")
        _, owner_skills, _ = _resolve_member_mounts(ctx, owner_member, pulse=bound_pulse)
        if owner_skills:
            used_sk = [s for s in owner_skills if s in src.mounted_skills_read]
            sk_tail = f" ({', '.join(f'`{s}`' for s in used_sk[:3])})" if used_sk else ""
            clauses.append(
                f"owner opened {len(used_sk)}/{len(owner_skills)} mounted `SKILL.md`{sk_tail}"
            )
        if ctx.custom_shared_artifacts:
            read_c = [a for a in ctx.custom_shared_artifacts if a in src.shared_artifacts_read]
            sh_tail = f" ({', '.join(f'`{a}`' for a in read_c[:3])})" if read_c else ""
            clauses.append(
                f"owner read {len(read_c)}/{len(ctx.custom_shared_artifacts)} custom `shared/` diagnostic file(s){sh_tail}"
            )
        if src.diagnostic_commands_run:
            clauses.append(
                "owner executed diagnostic/skill script(s): "
                + ", ".join(f"`{d}`" for d in src.diagnostic_commands_run[:3])
            )
    return f"  - grounding & genuine-use proof: {'; '.join(clauses)}" if clauses else ""


def _format_action_ownership_lines(
    ctx: SessionTelemetryContext,
    live_auth: Sequence[str],
    live_qnotices: Sequence[Mapping[str, object]],
    stop: task_state.TaskStop | None,
) -> list[str]:
    out: list[str] = []
    blockers: list[str] = []
    if live_auth:
        blockers.append(f"CLI sign-in required on {', '.join(f'`{h}`' for h in live_auth)}")
    if ctx.experiment_blocker:
        blockers.append(f"resource blocker: {ctx.experiment_blocker}")
    exh = [m for m, e in ctx.agent_states.items() if e.get("state") == "quota_exhausted"]
    q_blocked, q_failover = [], []
    for qn in live_qnotices:
        hk = str(qn.get("harness") or "").strip()
        raw_m, raw_fb = qn.get("models"), qn.get("active_fallbacks")
        ms = [str(m).strip() for m in raw_m if str(m).strip()] if isinstance(raw_m, list) else []
        fbs = [str(f).strip() for f in raw_fb if str(f).strip()] if isinstance(raw_fb, list) else []
        lbl = (
            f"`{hk}` ({', '.join(f'`{m}`' for m in ms)})"
            if hk and ms and not qn.get("whole_harness")
            else f"`{hk or 'provider'}`"
        )
        hint = f", resets in {rh}" if (rh := str(qn.get("reset_hint") or "").strip()) else ""
        if fbs and not exh:
            q_failover.append(
                f"{lbl} depleted{hint} (fallback: {', '.join(f'`{f}`' for f in fbs)})"
            )
        else:
            q_blocked.append(f"{lbl} exhausted{hint}")
    if q_blocked or exh:
        seat_txt = f" on {', '.join(f'`{m}`' for m in exh[:4])}" if exh else ""
        blockers.append(f"quota {'; '.join(q_blocked) or 'exhausted'}{seat_txt}")
    if q_failover:
        out.append(f"- Model quota failover active: {'; '.join(q_failover)}.")
    if stop is not None:
        out.append(f"- Recorded stop state: `{stop.cause}` ({stop.reason}).")
        if stop.is_budget_limit:
            blockers.append(f"stopped on `{stop.cause}` limit ({stop.reason})")
    if blockers:
        out.append(f"- Action ownership (awaiting user or external action): {'; '.join(blockers)}.")
    return out


def _format_member_permission_tag(role_name: str) -> str:
    """Return an explicit read-only boundary tag for roles prohibited from mutating candidate code."""
    low = role_name.strip().lower()
    if low == "experimenter":
        return "read-only candidate workspaces"
    if low in ("checker", "watchdog"):
        return "read-only"
    return ""


def _format_member_mount_clause(
    ctx: SessionTelemetryContext,
    skills: Sequence[str],
    kbs: Sequence[str],
    *,
    sep: str = ", ",
    prefix_mounted: bool = False,
    show_empty: bool = False,
) -> str:
    """Format mounted `skills` and `knowledge` tags concisely."""
    prefix = "mounted " if prefix_mounted else ""
    clauses: list[str] = []
    for vals, defaults, noun in (
        (skills, ctx.session_skill_slugs, "skills"),
        (kbs, ctx.session_knowledge_slugs, "knowledge"),
    ):
        if vals:
            clauses.append(f"{prefix}{noun}: {', '.join(f'`{v}`' for v in vals)}")
        elif show_empty and defaults:
            clauses.append(f"{prefix}{noun}: none")
    return "".join(f"{sep}{c}" for c in clauses)


def _format_cache_recency_clause(ctx: SessionTelemetryContext) -> str:
    """Summarize session-added primary `cache/` entries and newest entry age when non-empty."""
    lit_dir, repos_dir = resolve_cache_subdirs(ctx.session_dir)
    lit_entries, repo_entries = list_cached_corpus_entries(
        literature_dir=lit_dir,
        repos_dir=repos_dir,
        session_dir=ctx.session_dir,
    )
    mtimes: list[float] = []
    for entry in (*lit_entries, *repo_entries):
        with suppress(OSError):
            mtimes.append(entry.stat().st_mtime)
    if not mtimes:
        return ""
    now_ep = time.time()
    cur_el = float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    birth_ep = now_ep - max(cur_el, 0.0) - 60.0
    rev_file = ctx.session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
    if rev_file.is_file():
        with suppress(OSError):
            birth_ep = min(birth_ep, rev_file.stat().st_mtime - 5.0)
    added_n = sum(1 for mt in mtimes if mt >= birth_ep)
    return (
        f" ({added_n} added/updated in this session, "
        f"newest entry {max(0, round(now_ep - max(mtimes)))}s ago)"
    )


def _format_pulse_genuine_use_clause(
    ctx: SessionTelemetryContext,
    pulse: MemberInFlightPulse,
    *,
    mounted_skills: tuple[str, ...],
    total_cached_entries: int,
) -> str:
    """Render side-by-side local `knowledge/`, external `cache/`, `shared/`, and `SKILL.md` read proof."""
    role_low = (pulse.role or "").strip().lower()
    if role_low in _OVERSIGHT_ROLE_NAMES:
        return ""
    bits: list[str] = []
    if pulse.knowledge_articles_read:
        more_kb = (
            f" +{len(pulse.knowledge_articles_read) - 3}"
            if len(pulse.knowledge_articles_read) > 3
            else ""
        )
        bits.append(
            f"local knowledge cards opened: "
            f"{', '.join(f'`{k}`' for k in pulse.knowledge_articles_read[:3])}{more_kb}"
        )
    elif (
        ctx.available_knowledge_articles_count > 0
        and role_low in ("explorer", "maintainer", "")
        and pulse.tool_calls_total >= 6
    ):
        bits.append(f"local knowledge cards opened: 0/{ctx.available_knowledge_articles_count}")
    if pulse.cache_sources_read:
        more = f" +{len(pulse.cache_sources_read) - 4}" if len(pulse.cache_sources_read) > 4 else ""
        bits.append(
            f"external cache opened: {', '.join(f'`{c}`' for c in pulse.cache_sources_read[:4])}{more}"
        )
    elif total_cached_entries > 0 and role_low in ("explorer", "") and pulse.tool_calls_total >= 6:
        bits.append(f"external cache opened: 0/{total_cached_entries}")
    if role_low == "explorer" and pulse.tool_calls_total >= 4:
        own_ext_fetches = pulse.external_research_calls + pulse.external_fetch_commands
        bits.append(f"independent ext search/fetch: {own_ext_fetches}")
    if mounted_skills:
        read_sk = [s for s in mounted_skills if s in pulse.mounted_skills_read]
        if read_sk:
            unread = [s for s in mounted_skills if s not in pulse.mounted_skills_read]
            unr_txt = (
                f", unread: {', '.join(f'`{s}`' for s in unread[:3])}"
                if unread and pulse.tool_calls_total >= 4
                else ""
            )
            bits.append(
                f"SKILL.md opened {len(read_sk)}/{len(mounted_skills)} "
                f"({', '.join(f'`{s}`' for s in read_sk[:3])}{unr_txt})"
            )
        elif pulse.tool_calls_total >= 4:
            bits.append(f"SKILL.md opened 0/{len(mounted_skills)}")
    if pulse.shared_artifacts_read:
        bits.append(
            f"`shared/` read: {', '.join(f'`{s}`' for s in pulse.shared_artifacts_read[:4])}"
        )
    elif (
        ctx.custom_shared_artifacts
        and role_low in ("explorer", "maintainer", "")
        and pulse.tool_calls_total >= 6
    ):
        bits.append(f"custom `shared/` diagnostics read: 0/{len(ctx.custom_shared_artifacts)}")
    if pulse.diagnostic_commands_run:
        bits.append(
            f"diag/skill scripts run: {', '.join(f'`{c}`' for c in pulse.diagnostic_commands_run[:3])}"
        )
    return f", genuine-read/use [{'; '.join(bits)}]" if bits else ""


def _build_skills_and_diagnostic_artifacts_line(ctx: SessionTelemetryContext) -> str:
    """Reconcile per-role mounted skills and knowledge bases against on-disk `shared/` diagnostic artifacts."""
    shared_dir, now_ep = ctx.session_dir / SHARED_DIR_NAME, time.time()
    artifacts: list[tuple[str, int, int]] = []
    for rel in ctx.custom_shared_artifacts:
        with suppress(OSError):
            st = (shared_dir / rel).stat()
            artifacts.append((rel, st.st_size, max(0, round(now_ep - st.st_mtime))))
    if not (ctx.session_skill_slugs or ctx.session_knowledge_slugs or artifacts):
        return ""

    role_sk: dict[str, set[str]] = {}
    role_all_sk: dict[str, bool] = {}
    seat_sk: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    role_kb: dict[str, set[str]] = {}
    seat_kb: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for m_key, m_entry in sorted(ctx.agent_states.items()):
        r_name = str(m_entry.get("role") or "").strip()
        if m_entry.get("state") == "retired" or not r_name or r_name in ("Coordinator", "Checker"):
            continue
        _, m_sk, m_kb = _resolve_member_mounts(ctx, m_key)
        seat_short = m_key.rsplit("/", 1)[-1]
        if ctx.session_skill_slugs:
            role_sk.setdefault(r_name, set()).update(m_sk)
            seat_sk.setdefault(r_name, []).append((seat_short, m_sk))
            if m_sk and set(m_sk) == set(ctx.session_skill_slugs):
                role_all_sk[r_name] = True
        if ctx.session_knowledge_slugs:
            role_kb.setdefault(r_name, set()).update(m_kb)
            seat_kb.setdefault(r_name, []).append((seat_short, m_kb))

    need_sk = not role_sk and bool(ctx.session_skill_slugs)
    need_kb = not role_kb and bool(ctx.session_knowledge_slugs)
    team = (
        ctx.task_submission.get("agent_team") if isinstance(ctx.task_submission, Mapping) else None
    )
    roles = team.get("roles") if (need_sk or need_kb) and isinstance(team, Mapping) else None
    if isinstance(roles, Mapping):
        for r_raw, allocs in roles.items():
            if r_raw in ("Coordinator", "Checker") or not isinstance(allocs, list):
                continue
            for alloc in (a for a in allocs if isinstance(a, Mapping) and a.get("quota") != 0):
                for need, key, defaults, dest, mark_all in (
                    (need_sk, "skills", ctx.session_skill_slugs, role_sk, True),
                    (need_kb, "knowledge", ctx.session_knowledge_slugs, role_kb, False),
                ):
                    if not need:
                        continue
                    raw = alloc.get(key)
                    vals = (
                        [str(x).strip() for x in raw if str(x).strip()]
                        if isinstance(raw, list) and raw
                        else list(defaults)
                    )
                    dest.setdefault(str(r_raw), set()).update(vals)
                    if mark_all and not (isinstance(raw, list) and raw):
                        role_all_sk[str(r_raw)] = True

    clauses: list[str] = []
    if role_sk:
        all_sk_set = set(ctx.session_skill_slugs)
        sk_parts: list[str] = []
        for r in sorted(role_sk):
            seats = seat_sk.get(r, [])
            if len(seats) > 1 and len({frozenset(sks) for _, sks in seats}) > 1:
                bits = [
                    f"`{sn}`=all {len(sks)}"
                    if all_sk_set and set(sks) == all_sk_set and len(sks) > 3
                    else (
                        f"`{sn}`=[{', '.join(f'`{s}`' for s in sks[:4])}"
                        f"{f' (+{len(sks) - 4})' if len(sks) > 4 else ''}]"
                        if sks
                        else f"`{sn}`=none"
                    )
                    for sn, sks in seats[:6]
                ]
                if len(seats) > 6:
                    bits.append(f"+{len(seats) - 6} more")
                sk_parts.append(f"{r} (sharded: {', '.join(bits)})")
            else:
                ms = sorted(role_sk[r])
                if not ms:
                    sk_parts.append(f"{r}: none")
                elif role_all_sk.get(r) and len(ms) > 4:
                    sk_parts.append(
                        f"{r}: all {len(ms)} ({', '.join(f'`{s}`' for s in ms[:3])}, ...)"
                    )
                else:
                    sk_parts.append(
                        f"{r}: {', '.join(f'`{s}`' for s in ms[:5])}"
                        f"{f' (+{len(ms) - 5} more)' if len(ms) > 5 else ''}"
                    )
        clauses.append("role skill mounts: " + "; ".join(sk_parts))
    elif ctx.session_skill_slugs:
        clauses.append(f"{len(ctx.session_skill_slugs)} session skill(s) snapshotted")

    if ctx.session_knowledge_slugs:
        if role_kb:
            all_kbs = set(ctx.session_knowledge_slugs)
            kb_parts: list[str] = []
            for r in sorted(role_kb):
                seats = seat_kb.get(r, [])
                if len(seats) > 1 and len({frozenset(kbs) for _, kbs in seats}) > 1:
                    bits = [
                        f"`{sn}`=all {len(sk)}"
                        if all_kbs and set(sk) == all_kbs and len(sk) > 2
                        else (
                            f"`{sn}`=[{', '.join(f'`{k}`' for k in sk)}]" if sk else f"`{sn}`=none"
                        )
                        for sn, sk in seats[:6]
                    ]
                    if len(seats) > 6:
                        bits.append(f"+{len(seats) - 6} more")
                    kb_parts.append(f"{r} (sharded: {', '.join(bits)})")
                else:
                    kb_parts.append(
                        f"{r}: {', '.join(f'`{k}`' for k in sorted(role_kb[r])) or 'none'}"
                    )
            clauses.append("role knowledge mounts: " + "; ".join(kb_parts))
        else:
            clauses.append(
                "snapshotted knowledge: " + ", ".join(f"`{k}`" for k in ctx.session_knowledge_slugs)
            )

    if artifacts:
        art_txt = ", ".join(
            f"`shared/{r}` ({sz / 1024.0:.1f} KB, updated {ag}s ago)" for r, sz, ag in artifacts[:6]
        )
        more = f", +{len(artifacts) - 6} more in `shared/`" if len(artifacts) > 6 else ""
        clauses.append(f"on-disk `shared/` diagnostic/harness artifacts: {art_txt}{more}")
    elif ctx.session_skill_slugs:
        clauses.append("on-disk `shared/` diagnostic/harness artifacts: none produced yet")
    return f"- Skill mounts and diagnostic artifacts on disk: {' | '.join(clauses)}."


def _resolve_item_eval_report_metadata(
    pool: ExplorationPool, item: ExplorationItem
) -> tuple[int, str, float | None, float | None]:
    cmd_cnt = len(item.experiment_commands)
    exec_mode = str(item.execution_mode or "").strip()
    load_s = float(item.startup_load_seconds) if item.startup_load_seconds is not None else None
    act_s = float(item.active_eval_seconds) if item.active_eval_seconds is not None else None

    if item.exploration_id and (not cmd_cnt or not exec_mode or (load_s is None and act_s is None)):
        rep = pool.item_file(item.exploration_id, EXPERIMENT_REPORT_FILENAME, name=item.name)
        if (obj := read_json_object(rep)) is not None:
            if not cmd_cnt and isinstance(cmds := obj.get("experiment_commands"), list):
                cmd_cnt = len(cmds)
            if not exec_mode and isinstance(rm := obj.get("execution_mode"), str):
                exec_mode = rm.strip()
            if (
                load_s is None
                and isinstance(rl := obj.get("startup_load_seconds"), int | float)
                and not isinstance(rl, bool)
            ):
                load_s = float(rl)
            if (
                act_s is None
                and isinstance(ra := obj.get("active_eval_seconds"), int | float)
                and not isinstance(ra, bool)
            ):
                act_s = float(ra)
    if not exec_mode and item.prior_stage_evaluations:
        last_st = item.prior_stage_evaluations[-1]
        exec_mode = str(last_st.execution_mode or "").strip()
        if load_s is None and last_st.startup_load_seconds is not None:
            load_s = float(last_st.startup_load_seconds)
        if act_s is None and last_st.active_eval_seconds is not None:
            act_s = float(last_st.active_eval_seconds)
    return cmd_cnt, exec_mode, load_s, act_s


def _build_inspected_nodes_lines(
    ctx: SessionTelemetryContext,
    *,
    candidate_ids: Sequence[str],
    frontier: FrontierSummary,
    show_eval_pool: bool,
    include_spend: bool,
    pulses: Sequence[MemberInFlightPulse] = (),
    already_reviewed_settled_ids: Sequence[str] | set[str] | frozenset[str] = (),
    incremental_watchdog_turn: bool = False,
    verification_workspaces: Mapping[str, Path] | None = None,
) -> list[str]:
    if ctx.pool is None:
        return []
    targets = {str(cid).strip() for cid in candidate_ids if str(cid).strip()}
    reviewed_settled = (
        {str(cid).strip() for cid in already_reviewed_settled_ids if str(cid).strip()}
        if not targets
        else set()
    )
    tail_ids, active_st = {id(it) for it in ctx.items[-4:]}, pool_mod.ACTIVE_EXPLORATION_STATUSES
    folded_reviewed_settled: list[ExplorationItem] = []
    if targets:
        inspected = [it for it in ctx.items if it.exploration_id in targets]
    else:
        inspected = []
        for it in ctx.items:
            eid = (it.exploration_id or "").strip()
            if it.status in active_st:
                inspected.append(it)
            elif eid and reviewed_settled and it.status in pool_mod.SETTLED_EXPLORATION_STATUSES:
                if eid in reviewed_settled:
                    folded_reviewed_settled.append(it)
                else:
                    inspected.append(it)
            elif id(it) in tail_ids:
                inspected.append(it)
    if not inspected and not folded_reviewed_settled:
        return []

    pulse_by_item = {iid: p for p in pulses for iid in p.item_ids}
    state_member_by_item: dict[str, str] = {}
    for m_key, m_entry in ctx.agent_states.items():
        if m_entry.get("role") != "Checker" and isinstance(
            raw_ids := m_entry.get("item_ids"), list
        ):
            for raw_id in raw_ids:
                if cid := str(raw_id).strip():
                    state_member_by_item.setdefault(cid, m_key)

    facets = [
        *(["spend"] if include_spend else []),
        *(["measurements"] if show_eval_pool else []),
        "raw file changes",
    ]
    out = [
        f"\n{'Nodes' if show_eval_pool else 'Candidates'} to inspect on disk ({format_human_list(facets)}):"
    ]
    root_base = ctx.items_by_id.get(BASELINE_ID)

    for item in inspected:
        eid = item.exploration_id or "?"
        ws_ovr = (verification_workspaces or {}).get(eid)
        nu = ctx.usage.by_node.get(eid)
        spend_txt = (
            f", {format_token_count(nu.total_tokens) if nu else '0'} tok, {format_usd(nu.cost_usd if nu else 0.0)}"
            if include_spend
            else ""
        )
        dur_s = item.node_duration_seconds(ctx.usage.active_seconds)
        parents_txt = ", ".join(f"`#{pid}`" for pid in item.parent_exploration_ids) or "none"
        bp = pulse_by_item.get(eid)
        default_owner = (
            f"{item.workgroup_name}/{item.explorer_name}"
            if item.workgroup_name and item.explorer_name
            else (item.explorer_name or "")
        )
        owner = bp.member if bp is not None else state_member_by_item.get(eid, default_owner)
        node_sk_txt = ""
        if include_spend and (owner or ctx.session_skill_slugs or ctx.session_knowledge_slugs):
            n_spec, n_sk, n_kb = _resolve_member_mounts(ctx, owner, pulse=bp)
            owner_tag = f", owner `{owner}`" if owner else ""
            spec_tag = f" ({n_spec})" if n_spec else ""
            custom_sk = () if set(n_sk) == set(ctx.session_skill_slugs) else n_sk
            custom_kb = () if set(n_kb) == set(ctx.session_knowledge_slugs) else n_kb
            node_sk_txt = (
                f"{owner_tag}{spec_tag}"
                f"{_format_member_mount_clause(ctx, custom_sk, custom_kb, prefix_mounted=True)}"
            )
        adopted_txt = (
            f", adopted: {', '.join(f'`{c}`' for c in item.adopted_conditions) if item.adopted_conditions else 'none (stepping-stone / unpromoted)'}"
            if (show_eval_pool or item.adopted_conditions)
            else ""
        )
        out.append(
            f"- Node `#{eid}` ({item.name}, status `{item.status}`, parents: {parents_txt}{node_sk_txt}{adopted_txt}): "
            f"{f'{dur_s:.1f}s' if dur_s is not None else '0.0s'} active work{spend_txt}."
        )
        if (
            include_spend
            and eid != BASELINE_ID
            and (
                g_line := _build_node_genuine_grounding_line(
                    ctx, item, owner_member=owner, bound_pulse=bp
                )
            )
        ):
            out.append(g_line)

        if (
            show_eval_pool or item.measurements or item.prior_stage_evaluations
        ) and item.exploration_id:
            cmd_cnt, exec_mode, load_s, act_s = _resolve_item_eval_report_metadata(ctx.pool, item)
            eff_parts = [
                *([f"execution_mode=`{exec_mode}`"] if exec_mode else []),
                *(
                    [
                        f"load {round(float(load_s or 0.0), 1):g}s / "
                        f"eval {round(float(act_s or 0.0), 1):g}s"
                    ]
                    if (load_s is not None or act_s is not None)
                    else []
                ),
                *([f"wall {tot_exp}s"] if (tot_exp := item.total_experiment_seconds()) > 0 else []),
            ]
            eff_hdr = f"; {', '.join(eff_parts)}" if eff_parts else ""
            warm_note = (
                " (warm/hot formal run: verify `warm_state_hygiene` receipt, zero residual cache hits, and output workload conservation in `artifacts/`)"
                if (not include_spend and exec_mode in ("warm_reuse", "hot_reload"))
                else ""
            )
            if not item.measurements and not item.prior_stage_evaluations:
                exp_c = mc.format_declared_expected_vs_parents(
                    item,
                    ctx.items_by_id,
                    frontier.baselines_by_key,
                    evaluation_mode=_resolve_inflight_item_eval_mode(ctx, eid),
                    include_role_tag=True,
                )
                out.append(
                    f"  - evaluation log: no measurements yet ({cmd_cnt} cmd(s){eff_hdr}"
                    f"{f'; declared expected: {exp_c}' if exp_c else ''})"
                )
            else:
                out.append(f"  - evaluation log ({cmd_cnt} cmd(s){eff_hdr}){warm_note}:")
                for st in item.prior_stage_evaluations:
                    s_parts = [
                        f"`{sm.condition} / {sm.metric}`={mc.format_landmark_number(sm.value)}"
                        f"{f' {sm.unit}' if sm.unit else ''} ({sm.status})"
                        for sm in st.measurements[:4]
                        if sm.value is not None
                    ]
                    if s_parts:
                        topo_tag = (
                            f", topology=`{st.topology_key}`"
                            if st.topology_key and st.topology_key != "default"
                            else ""
                        )
                        mode_tag = f", mode=`{st.execution_mode}`" if st.execution_mode else ""
                        out.append(
                            f"    * prior rung `{st.stage}` ({st.duration_seconds}s{mode_tag}{topo_tag}): {', '.join(s_parts)}"
                        )
                if eid != BASELINE_ID and (
                    reconcile_rows := mc.format_node_expectation_reconciliation(
                        item,
                        ctx.items_by_id,
                        frontier.baselines_by_key,
                        exec_mode_override=exec_mode or None,
                        load_seconds_override=load_s,
                        active_eval_seconds_override=act_s,
                    )
                ):
                    out.append("  - expectation vs actual: " + " | ".join(reconcile_rows))
                m_rows, align_notes = mc.format_recorded_measurement_comparisons(
                    item,
                    ctx.items_by_id,
                    frontier.baselines_by_key,
                    ctx.landmarks,
                    limit=6,
                    include_evidence=True,
                )
                out.extend(f"    * {row}" for row in (*m_rows, *align_notes))

        eff_ws = ws_ovr or (Path(item.code_workspace_path) if item.code_workspace_path else None)
        has_patch = bool(
            ctx.pool
            and item.exploration_id
            and ctx.pool.item_file(
                item.exploration_id, ledger_mod.WORKSPACE_PATCH_FILENAME, name=item.name
            ).is_file()
        )
        if eff_ws is None and not has_patch:
            continue

        out.extend(
            "  " + ln
            for ln in ledger_mod.collect_item_numstat_lines(
                ctx.pool,
                ctx.items_by_id,
                item,
                workspace_override=ws_ovr,
                include_unchanged_inventory=False,
            )
        )
        if eid == BASELINE_ID:
            continue
        if not include_spend:
            basis_lbl, cum_deltas = ledger_mod.resolve_cumulative_baseline_deltas(
                ctx.pool, ctx.items_by_id, item, workspace_override=ws_ovr
            )
            c_add, c_rem = sum(a for _, a, _ in cum_deltas), sum(r for _, _, r in cum_deltas)
            shown = (
                ", ".join(f"`{rel}` (+{a}/-{r})" for rel, a, r in cum_deltas[:12])
                if cum_deltas
                else "0 workspace files modified vs `#0`"
            )
            more = f", +{len(cum_deltas) - 12} more" if len(cum_deltas) > 12 else ""
            out.append(
                f"  - cumulative `#0 -> #{eid}` workspace manifest ({basis_lbl}, "
                f"{len(cum_deltas)} file(s), +{c_add}/-{c_rem} lines): {shown}{more}"
            )
        elif (
            not incremental_watchdog_turn
            and root_base is not None
            and not (
                (p_item := ledger_mod.resolve_parent_exploration_item(item, ctx.items_by_id))
                and p_item.exploration_id == BASELINE_ID
            )
            and eff_ws is not None
            and eff_ws.is_dir()
            and not (
                item.status == "retired"
                and not ledger_mod.collect_item_workspace_deltas(
                    ctx.pool, ctx.items_by_id, item, workspace_override=ws_ovr
                )
            )
            and (
                (root_base.code_workspace_path and Path(root_base.code_workspace_path).is_dir())
                or root_base.verified_workspace_fingerprint
                or root_base.submitted_workspace_fingerprint
            )
        ):
            out.extend(
                "  " + ln
                for ln in ledger_mod.collect_item_numstat_lines(
                    ctx.pool,
                    ctx.items_by_id,
                    item,
                    parent=root_base,
                    baseline_label="baseline #0 (cumulative)",
                    use_patch=False,
                    workspace_override=ws_ovr,
                    include_unchanged_inventory=False,
                )
            )
    if folded_reviewed_settled:
        recent_folded = folded_reviewed_settled[-8:]
        older_count = len(folded_reviewed_settled) - len(recent_folded)
        older_note = (
            f" (+{older_count} older in `{ctx.pool.directory}/`)" if older_count > 0 else ""
        )
        out.append(
            f"- Previously reviewed settled nodes (1-line folded; open `{ctx.pool.directory}/` "
            f"to re-inspect){older_note}:"
        )
        for fit in recent_folded:
            feid = fit.exploration_id or "?"
            if feid == BASELINE_ID:
                diff_tag = "baseline"
            else:
                f_deltas = ledger_mod.collect_item_workspace_deltas(ctx.pool, ctx.items_by_id, fit)
                if f_deltas:
                    f_add = sum(a for _, a, _ in f_deltas)
                    f_del = sum(r for _, _, r in f_deltas)
                    diff_tag = f"+{f_add}/-{f_del}L across {len(f_deltas)}f"
                else:
                    diff_tag = "+0/-0"
            f_nu = ctx.usage.by_node.get(feid)
            cost_tag = (
                f", {format_usd(f_nu.cost_usd)}"
                if include_spend and f_nu and f_nu.cost_usd > 0
                else ""
            )
            if fit.status == "mature":
                note_tag = (
                    f"adopted {', '.join(f'`{c}`' for c in fit.adopted_conditions[:2])}"
                    if fit.adopted_conditions
                    else "stepping-stone"
                )
            else:
                raw_stop = " ".join((fit.branch_stop_reason or "retired").split())
                note_tag = raw_stop[:80] + ("…" if len(raw_stop) > 80 else "")
            out.append(
                f"  - `#{feid}` (`{fit.status}`, {diff_tag}{cost_tag}): {fit.name} — {note_tag}"
            )
    return out


# ------------------------------------------------------------------
# Pure local formatting primitives
# ------------------------------------------------------------------


def _format_brief_node_seconds(seconds: float) -> str:
    mins, secs = divmod(max(0, round(seconds)), 60)
    if mins >= 60:
        hrs, rem_m = divmod(mins, 60)
        return f"{hrs}h{rem_m:02d}m" if rem_m else f"{hrs}h"
    return (
        f"{mins}m{secs:02d}s" if mins > 0 and secs > 0 else (f"{mins}m" if mins > 0 else f"{secs}s")
    )


def _format_shared_doc(file_path: Path, display_label: str, missing_note: str = "missing") -> str:
    if not file_path.is_file():
        return f"`{display_label}` {missing_note}"
    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        return f"`{display_label}` unreadable"
    line_n = len(raw_bytes.decode("utf-8", errors="replace").splitlines())
    return f"`{display_label}` ({line_n} lines, {len(raw_bytes) / 1024.0:.1f} KB)"


def _safe_iterdir(directory: Path) -> list[Path]:
    with suppress(OSError):
        return list(directory.iterdir())
    return []


def _coerce_int(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int | float):
        return int(raw)
    return int(raw.strip()) if isinstance(raw, str) and raw.strip().lstrip("-").isdigit() else 0
