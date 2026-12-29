# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Audience-specific Screen-1 status header, blind-Checker header, and Stigmergy overview renderers.

Projects read-only snapshots (`telemetry_snapshot.py`), multi-anchor frontier analysis
(`frontier_ledger.py`), pure diagnostic summaries (`status_diagnostics.py`), and per-node/seat
renderers (`status_node_views.py`) into four audience-tailored factual briefings at zero LLM tokens:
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
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage.summary import format_token_count, format_usd
from forersi.utils.prompt_renderer import (
    format_human_wake_reasons,
    summarize_wake_reasons_compact,
)
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes.evaluation import metrics as mc
from forersi.workflow_runtimes.evaluation.metrics import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    format_seconds,
    summarize_evaluation_turnaround_telemetry,
    task_state,
)
from forersi.workflow_runtimes.exploration_pool.task_state import REFERENCE_LANDMARKS_FILENAME
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    SHARED_DIR_NAME,
    extract_target_profile_top_bottleneck,
)
from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
from forersi.workflow_runtimes.monitoring import budget_pacing as spend_mod
from forersi.workflow_runtimes.monitoring.activity_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.monitoring.frontier_ledger import (
    FrontierSummary,
    build_unabsorbed_frontier_nodes_line,
    extract_dead_end_triples,
    format_recent_promotions_clause,
    summarize_frontier_ledger,
)
from forersi.workflow_runtimes.monitoring.status_diagnostics import (
    analyze_idle_hardware_explorer_grind,
    analyze_node_velocity_and_roi,
    analyze_runtime_health,
    resolve_inflight_item_eval_mode,
    resolve_member_mounts,
)
from forersi.workflow_runtimes.monitoring.status_node_views import (
    format_inspected_nodes_lines,
    format_live_pulse_line,
    format_member_mount_clause,
    format_member_permission_tag,
    format_skills_and_diagnostic_artifacts_line,
)
from forersi.workflow_runtimes.monitoring.team_queueing import TeamQueueingSnapshot
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    CacheCorpusSnapshot,
    EvaluationQueueSnapshot,
    SessionTelemetryContext,
    collect_session_telemetry_metrics,
    compute_session_team_queueing,
    load_session_telemetry_context,
    resolve_network_reachability,
    sample_session_pulses,
    summarize_cache_corpus,
    summarize_evaluation_queue_backlog,
    summarize_full_evaluation_durations,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspaces.change_summary import build_screen1_footprint_lines
from forersi.workflow_runtimes.workspaces.diff_collector import collect_session_shared_diff_lines
from forersi.workflow_runtimes.workspaces.reclamation import inspect_workspace_disk_waterline

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "build_checker_header",
    "build_screen1_hot_index",
    "build_session_overview",
    "build_status_header",
]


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
    When `include_spend=False`, strips any caller-supplied `pulses` at entry and bypasses
    spend/queueing/transcript scans so blind-review turns stay fast and leak-free.

    Rendering flow:
        scrub pulses when include_spend=False --> load_session_telemetry_context (read-only)
          --> summarize_cache_corpus (single filesystem pass)
          --> [include_spend=True or prior_expectation]
                sample pulses once --> queue backlog + team queueing + telemetry metrics
          --> [include_spend=False, no prior_expectation]
                direct disk waterline + network reachability (skip spend/queue/transcript scans)
          --> summarize_frontier_ledger (when evaluation pool is active)
          --> assemble audience-gated sections & inspected/folded node rows
    """
    pulses = pulses if include_spend else ()
    need_spend = include_spend or bool(prior_expectation)
    ctx = load_session_telemetry_context(
        session_directory,
        companion_session_directory=companion_session_directory,
        include_spend=need_spend,
    )
    show_eval = ctx.uses_eval_pool
    cache_corpus = summarize_cache_corpus(ctx)
    if include_spend and not pulses:
        pulses = sample_session_pulses(ctx.session_dir, items=ctx.items)

    metrics: Mapping[str, int | float | str] | None = None
    queue_backlog: EvaluationQueueSnapshot | None = None
    team_queueing: TeamQueueingSnapshot | None = None
    if need_spend:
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
            cache_corpus=cache_corpus,
        )
        disk_severity = str(metrics.get("disk_waterline") or "ok")
        disk_free_gib = _coerce_optional_float(metrics.get("disk_free_gib"))
        net_reachability = str(metrics.get("network_reachability") or "unknown")
        study_rounds = _coerce_int(metrics.get("study_rounds"))
    else:
        disk_status = inspect_workspace_disk_waterline(ctx.session_dir)
        disk_severity = disk_status.severity if disk_status is not None else "ok"
        disk_free_gib = disk_status.free_gib if disk_status is not None else None
        net_reachability = resolve_network_reachability(
            ctx, network_reachability=network_reachability
        )
        study_rounds = _coerce_int(ctx.checkpoint_data.get("study_rounds"))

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
    if include_spend and metrics is not None:
        lines.append(_format_global_structural_io_ledger_line(ctx, metrics))
        if health_pulse := _format_runtime_health_pulse_line(ctx, pulses=pulses):
            lines.append(health_pulse)
    else:
        exec_eff = ctx.execution_efficiency if show_eval else None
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
        build_screen1_footprint_lines(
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
    if (
        disk_alert := _format_disk_waterline_warning(ctx.session_dir, disk_severity, disk_free_gib)
    ) is not None:
        lines.append(disk_alert)
    if show_eval and include_spend and queue_backlog is not None:
        lines.extend(
            _format_eval_pipeline_lines(
                ctx,
                frontier=frontier,
                queue_backlog=queue_backlog,
                team_queueing=team_queueing,
                pulses=pulses,
            )
        )
    if ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)
    if prior_expectation and metrics is not None:
        lines.append(_format_prior_expectation_delta_line(prior_expectation, metrics))

    lines.append(
        _format_research_and_anchors_line(
            ctx,
            cache_corpus=cache_corpus,
            network_reachability=net_reachability,
            study_rounds=study_rounds,
            include_spend=include_spend,
        )
    )
    if include_spend and (skill_diag := format_skills_and_diagnostic_artifacts_line(ctx)):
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
        lines.append(_format_first_lap_hypothesis_line(first_lap_summary))

    if show_eval:
        hdr = (
            "\nWhere the numbers stand against `#0` and external floors/targets:"
            if ctx.landmarks
            else "\nWhere the numbers stand against `#0` baseline:"
        )
        lines.extend([hdr, *frontier.rows])

    lines.extend(
        format_inspected_nodes_lines(
            ctx,
            candidate_ids=candidate_ids,
            frontier=frontier,
            show_eval_pool=show_eval,
            include_spend=include_spend,
            pulses=pulses,
            cache_disk_names=cache_corpus.entry_names_lower,
            already_reviewed_settled_ids=already_reviewed_settled_ids,
            incremental_watchdog_turn=incremental_watchdog_turn,
            verification_workspaces=verification_workspaces,
        )
    )
    if shared_diffs := collect_session_shared_diff_lines(ctx.session_dir):
        lines.extend(["\nShared directory changes since baseline:", *shared_diffs])

    if pulses:
        cur_elapsed = ctx.effective_elapsed_seconds
        tot_cache = cache_corpus.fulltext_papers + cache_corpus.external_repos
        lines.append("\nLive in-flight worker activity:")
        for p in pulses:
            raw_started = (ctx.agent_states.get(p.member) or {}).get("turn_started_at_seconds")
            age_s = (
                max(0, int(cur_elapsed - float(raw_started)))
                if isinstance(raw_started, int | float) and not isinstance(raw_started, bool)
                else None
            )
            lines.append(format_live_pulse_line(ctx, p, age_s, tot_cache))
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
        ctx = load_session_telemetry_context(sdir, include_spend=include_spend)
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
            usage=workflow.cached_usage_summary if include_spend else None,
            active_seconds=workflow.task.elapsed_seconds,
            include_spend=include_spend,
        )

    show_eval_snap = ctx.uses_eval_pool
    snap_pulses = (
        sample_session_pulses(sdir, items=ctx.items) if include_spend and show_eval_snap else ()
    )
    queue_backlog = (
        summarize_evaluation_queue_backlog(ctx) if (include_spend or show_eval_snap) else None
    )
    team_queueing = (
        compute_session_team_queueing(ctx, queue_backlog=queue_backlog)
        if queue_backlog is not None
        else None
    )
    if include_spend:
        metrics = collect_session_telemetry_metrics(
            sdir,
            pulses=snap_pulses,
            context=ctx,
            queue_backlog=queue_backlog,
            team_queueing=team_queueing,
        )
        disk_severity = str(metrics.get("disk_waterline") or "ok")
        disk_free_gib = _coerce_optional_float(metrics.get("disk_free_gib"))
    else:
        metrics = None
        disk_status = inspect_workspace_disk_waterline(sdir)
        disk_severity = disk_status.severity if disk_status is not None else "ok"
        disk_free_gib = disk_status.free_gib if disk_status is not None else None

    counts: dict[str, int] = {}
    retired: list[str] = []
    for it in ctx.items:
        counts[it.status] = counts.get(it.status, 0) + 1
        if it.status == "retired" and it.exploration_id != BASELINE_ID:
            reason = " ".join((it.branch_stop_reason or "falsified or retired").split())[:140]
            retired.append(f"- `#{it.exploration_id}` ({it.name}): {reason}")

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
        if (include_spend and metrics is not None)
        else f"- Runtime so far: {int(ctx.usage.active_seconds or 0)}s active elapsed.",
        f"- Exploration tree: {counts_txt}; {ctx.session_knowledge_articles_count} session "
        f"knowledge card(s){pkg_txt}; {len(WatchdogReports(sdir).list())} Watchdog review(s) logged.",
    ]
    from forersi.agent_runtimes.account_profiles import format_session_model_family_readiness_line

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
    if show_eval_snap and queue_backlog is not None:
        lines.append(_format_synthesis_policy_line(ctx))
        lines.extend(
            _format_eval_pipeline_lines(
                ctx,
                frontier=frontier_snap,
                queue_backlog=queue_backlog,
                team_queueing=team_queueing,
                pulses=snap_pulses,
            )
        )
    if include_spend and (skill_diag := format_skills_and_diagnostic_artifacts_line(ctx)):
        lines.append(skill_diag)
    if (
        disk_alert := _format_disk_waterline_warning(sdir, disk_severity, disk_free_gib)
    ) is not None:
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
            ctx,
            live_auth,
            live_qnotices,
            task_state.read_task_stop(sdir),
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

    agent_lines: list[str] = []
    for m, e in ctx.agent_states.items():
        if e.get("role") == "Coordinator" or e.get("state") == "retired":
            continue
        profile = resolve_member_mounts(ctx, m)
        mount_tag = format_member_mount_clause(
            ctx, profile.skills, profile.knowledge, show_empty=True
        )
        perm_tag = format_member_permission_tag(str(e.get("role") or ""))
        raw_ids = e.get("item_ids")
        items_txt = (
            ", ".join(f"`#{i}`" for i in raw_ids)
            if isinstance(raw_ids, list) and raw_ids
            else "none"
        )
        agent_lines.append(
            f"- `{m}` ({e.get('role')}"
            + (f", {perm_tag}" if perm_tag else "")
            + (f", specialty {profile.specialty!r}" if profile.specialty else "")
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
    ctx = load_session_telemetry_context(session_directory, include_spend=include_spend)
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
        if unabs := build_unabsorbed_frontier_nodes_line(ctx.items):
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
# Session-level ledger, health pulse, and evaluation pipeline formatters
# ------------------------------------------------------------------


def _format_disk_waterline_warning(
    session_dir: Path,
    severity: str,
    free_gib: float | None,
) -> str | None:
    sev = severity.strip().lower()
    if sev not in ("low", "critical") or free_gib is None or free_gib < 0.0:
        return None
    return (
        f"- Disk space warning ({sev}): {free_gib:.2f} GiB free on `{session_dir}`; "
        "automatic low-waterline CoW workspace reclamation is active (always protecting `#0`, "
        "leading `mature` frontier nodes, active nodes, `workspace.patch`, and `record.md`)."
    )


def _format_prior_expectation_delta_line(
    prior_expectation: Mapping[str, object],
    metrics: Mapping[str, int | float | str],
) -> str:
    exp_txt = str(prior_expectation.get("expected_delta_evidence") or "").strip() or "none recorded"
    reason_txt = summarize_wake_reasons_compact(
        str(prior_expectation.get("prior_due_reason") or "").strip() or "initial"
    )
    pmap = (
        prev if isinstance(prev := prior_expectation.get("last_checkin_metrics"), Mapping) else {}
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
    return (
        f"- What changed since our last check-in (triggered earlier by {reason_txt}): "
        f"expected `{exp_txt}`; on-disk delta: {', '.join(d_parts)}."
    )


def _format_first_lap_hypothesis_line(first_lap_summary: Mapping[str, object]) -> str:
    rh = first_lap_summary.get("verification_horizon_sec")
    h_txt = (
        f"within {int(rh)}s"
        if isinstance(rh, int | float) and not isinstance(rh, bool) and int(rh) > 0
        else "on the next settled post-switch wave"
    )
    return (
        f"- Active workflow-switch first-lap hypothesis: mounted "
        f"`{first_lap_summary.get('switched_workflow_dir', '')}` "
        f"targeting {first_lap_summary.get('target_mechanism', '')}; we expect "
        f"{first_lap_summary.get('expected_observable_delta', '')} {h_txt} "
        f"(falsified if {first_lap_summary.get('falsification_signal', '')}); "
        f"{first_lap_summary.get('slots_on_active_workflow', 0)} slot(s) currently run the "
        f"new workflow and {first_lap_summary.get('slots_pinned_to_legacy_workflow', 0)} "
        f"legacy slot(s) are still draining."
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
        exec_eff = ctx.execution_efficiency
        reuse_tail = f", {exec_eff.format_summary(is_zh=False)}" if exec_eff.total_runs > 0 else ""
        recent_hw_tail = (
            f" / recent {recent_win_lbl} busy {float(metrics.get('recent_eval_hardware_busy_pct') or 0.0):.0f}%/"
            f"idle {float(metrics.get('recent_eval_hardware_idle_pct') or 0.0):.0f}%"
            if recent_win_s >= 60
            else ""
        )
        zhw_streak = int(metrics.get("zero_hardware_retire_streak") or 0)
        zdiff_streak = int(metrics.get("trailing_zero_diff_local_retire_streak") or 0)
        free_u_m = int(metrics.get("free_experiment_units") or 0)
        tot_u_m = int(metrics.get("experiment_resource_units") or 0)
        zhw_tail = (
            f", trailing zero-hw local self-retires {zhw_streak} "
            f"({zdiff_streak} with +0/-0 diff"
            f"{f', {free_u_m}/{tot_u_m} unit(s) free' if tot_u_m > 0 else ''})"
            if zhw_streak > 0
            else ""
        )
        hw_clause = (
            f"eval hardware busy {float(metrics.get('eval_hardware_busy_pct') or 0.0):.0f}%/"
            f"idle {float(metrics.get('eval_hardware_idle_pct') or 0.0):.0f}% cum{recent_hw_tail} "
            f"({int(metrics.get('experimenting_nodes') or 0)} running, "
            f"{int(metrics.get('queued_for_experiment_nodes') or 0)} queued across "
            f"{tot_u_m} unit(s), "
            f"{int(metrics.get('formal_evaluations') or 0)} formal eval(s), "
            f"{mature_n}/{settled_n} promoted{zhw_tail}{reuse_tail})"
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


def _format_runtime_health_pulse_line(
    ctx: SessionTelemetryContext,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> str:
    health = analyze_runtime_health(ctx, pulses=pulses)
    clauses: list[str] = []

    if health.cache_cliffs:
        top_cliffs = ", ".join(
            f"`{c.seat}` {format_token_count(c.uncached_tokens)} uncached "
            f"(hit {c.cache_hit_ratio * 100.0:.0f}%"
            f"{f', gap {round(c.idle_gap_seconds)}s' if c.idle_gap_seconds is not None else ''})"
            for c in health.cache_cliffs[:3]
        )
        more_c = f" +{len(health.cache_cliffs) - 3}" if len(health.cache_cliffs) > 3 else ""
        sess_hit = (
            f"session {health.session_cache_hit_rate * 100.0:.0f}%; "
            if health.session_cache_hit_rate is not None
            else ""
        )
        clauses.append(f"cache cliff ({sess_hit}{top_cliffs}{more_c})")
    elif health.session_cache_hit_rate is not None and health.session_total_input_tokens >= 20_000:
        clauses.append(f"cache hit {health.session_cache_hit_rate * 100.0:.0f}%")

    pool_alerts: list[str] = []
    if health.quota_exhausted_seats:
        pool_alerts.append(f"{len(health.quota_exhausted_seats)} seat(s) quota-exhausted")
    if health.auth_required_harnesses:
        pool_alerts.append(
            "auth required on " + ", ".join(f"`{h}`" for h in health.auth_required_harnesses[:3])
        )
    if health.quota_notice_tags:
        pool_alerts.append(
            "quota pressure "
            + ", ".join(
                f"`{hk}`" + (f" (resets {eta})" if eta else "")
                for hk, eta in health.quota_notice_tags
            )
        )
    if health.used_harnesses and (
        degraded_fams := _collect_degraded_oauth_pool_tags(ctx, health.used_harnesses)
    ):
        pool_alerts.append("pool lag: " + ", ".join(degraded_fams[:3]))
    if pool_alerts:
        clauses.append("account pool: " + "; ".join(pool_alerts))

    if health.experimenter_study_alerts:
        exp_tags = [
            f"`{a.member}` {'unleased on' if a.unleased else 'on'} `{a.step}`"
            f"{f' {format_seconds(a.age_seconds)}' if a.age_seconds is not None else ''}"
            f"{f' ({a.turn_tool_calls} turn tools)' if a.turn_tool_calls is not None else ''}"
            for a in health.experimenter_study_alerts[:2]
        ]
        clauses.append("Experimenter setup/study: " + ", ".join(exp_tags))

    return f"- Runtime health pulse: {'; '.join(clauses)}." if clauses else ""


def _collect_degraded_oauth_pool_tags(
    ctx: SessionTelemetryContext, used_harnesses: Sequence[str]
) -> list[str]:
    degraded: list[str] = []
    with suppress(Exception):
        from forersi.agent_runtimes.account_profiles import summarize_session_oauth_pool_health

        live_member_rows = tuple(ctx.agent_states.values())
        for norm_h in used_harnesses:
            health = summarize_session_oauth_pool_health(
                norm_h, ctx.session_dir, members=live_member_rows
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
                            f" (resets {fam.earliest_reset_eta})" if fam.earliest_reset_eta else ""
                        )
                        degraded.append(
                            f"`{short_h}` {fam.family} {fam.healthy_count}/{fam.enabled_count}{eta_txt}"
                        )
            elif health.healthy_count == 0 or health.healthy_count * 2 <= health.enabled_count:
                eta_txt = (
                    f" (resets {health.earliest_reset_eta})" if health.earliest_reset_eta else ""
                )
                degraded.append(
                    f"`{short_h}` {health.healthy_count}/{health.enabled_count}{eta_txt}"
                )
    return degraded


def _format_research_and_anchors_line(
    ctx: SessionTelemetryContext,
    *,
    cache_corpus: CacheCorpusSnapshot,
    network_reachability: str,
    study_rounds: int,
    include_spend: bool,
) -> str:
    sh_root = ctx.session_dir / SHARED_DIR_NAME
    stub_tail = (
        f" (plus {cache_corpus.literature_stubs} abstract/landing HTML stub(s) excluded from full-text count)"
        if cache_corpus.literature_stubs > 0
        else ""
    )
    recency_tail = (
        f" ({cache_corpus.added_in_session} added/updated in this session, "
        f"newest entry {cache_corpus.newest_entry_age_seconds}s ago)"
        if cache_corpus.newest_entry_age_seconds is not None
        else ""
    )
    cache_txt = (
        f"{cache_corpus.fulltext_papers} unpacked full-text paper(s) in `cache/literature/`"
        f"{stub_tail}, "
        f"{cache_corpus.external_repos} cloned external repo(s) in `cache/repos/`"
        f"{recency_tail}"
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
        f"- Primary research and shared anchors (network is `{network_reachability}`): "
        f"{study_rounds} study round(s) completed, {cache_txt}, {', '.join(extras)}."
    )


def _format_evaluation_queue_line(
    ctx: SessionTelemetryContext, q_snap: EvaluationQueueSnapshot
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
    if q_snap.interrupted_lease_count > 0:
        extras.append(
            f"{q_snap.interrupted_lease_count} interrupted/quarantined lease(s) holding units"
        )
    if q_snap.fit_non_deferred_count > 0 and q_snap.free_units > 0:
        gap_lbl = f" for {q_snap.idle_gap_seconds}s" if q_snap.idle_gap_seconds > 0 else ""
        extras.append(
            f"idle window: {q_snap.free_units} free unit(s){gap_lbl} with "
            f"{q_snap.fit_non_deferred_count} runnable item(s) waiting"
        )
    elif (
        q_snap.non_deferred_queued_nodes > 0
        and q_snap.experimenting_nodes == 0
        and q_snap.stalled_queue_seconds > 0
    ):
        extras.append(
            f"stalled queue with 0 active executions for {format_seconds(q_snap.stalled_queue_seconds)}"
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


def _format_eval_pipeline_lines(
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
    idle_grind_line = _format_idle_hardware_explorer_grind_line(
        ctx, queue_backlog=queue_backlog, frontier=frontier, pulses=pulses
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
            _format_node_velocity_and_roi_line(ctx, frontier=frontier),
            _format_inflight_expected_ambition_line(ctx, frontier=frontier),
            f"- Expectation vs actual calibration: {longitudinal}." if longitudinal else "",
            build_unabsorbed_frontier_nodes_line(ctx.items),
        )
        if ln
    ]


def _format_idle_hardware_explorer_grind_line(
    ctx: SessionTelemetryContext,
    *,
    queue_backlog: EvaluationQueueSnapshot,
    frontier: FrontierSummary,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> str:
    summary = analyze_idle_hardware_explorer_grind(ctx, queue_backlog=queue_backlog, pulses=pulses)
    if summary is None:
        return ""
    explorer_rows: list[str] = []
    for row in summary.explorer_rows:
        exp_clause = "unbound direction selection"
        if row.bound_item is not None:
            exp_txt = mc.format_declared_expected_vs_parents(
                row.bound_item,
                ctx.items_by_id,
                frontier.baselines_by_key,
                evaluation_mode=row.evaluation_mode,
                include_role_tag=False,
            )
            exp_clause = (
                f"`#{row.bound_item_id}`, expected {exp_txt}"
                if exp_txt
                else f"`#{row.bound_item_id}`"
            )
        elif row.bound_item_id:
            exp_clause = f"`#{row.bound_item_id}`"

        age_txt = (
            f"step elapsed {format_seconds(row.step_age_seconds)}"
            if row.step_age_seconds is not None
            else "running"
        )
        if row.turn_tool_calls is not None:
            slice_pct = (
                round(100.0 * row.turn_micro_slice_reads / row.slice_denominator)
                if row.slice_denominator > 0
                else 0
            )
            explorer_rows.append(
                f"`{row.member}` on `{row.step}` ({exp_clause}; {age_txt}, "
                f"{row.turn_tool_calls} turn tool call(s), "
                f"<=120L micro-slices {row.turn_micro_slice_reads}/{row.slice_denominator} [{slice_pct}%], "
                f"probes/execs={row.turn_exec_calls}, "
                f"{format_token_count(row.active_tokens)} tok / {format_usd(row.active_cost_usd)})"
            )
        else:
            explorer_rows.append(f"`{row.member}` on `{row.step}` ({exp_clause}; {age_txt})")

    if summary.free_units == summary.total_units and summary.idle_empty_queue_seconds > 0:
        cap_txt = (
            f"{summary.free_units}/{summary.total_units} evaluation unit(s) free with 0 queued runs "
            f"(100% of hardware idle for {format_seconds(summary.idle_empty_queue_seconds)})"
        )
    else:
        cap_txt = (
            f"{summary.free_units}/{summary.total_units} evaluation unit(s) free with 0 queued runs"
        )
    alert_tag = (
        "IDLE EVALUATION CAPACITY & LONG-TURN GRIND ALERT"
        if summary.flagged_grind
        else "Idle evaluation capacity & in-flight Explorer step pacing"
    )
    return f"- {alert_tag}: {cap_txt}; active Explorer seat(s): {'; '.join(explorer_rows)}."


def _format_node_velocity_and_roi_line(
    ctx: SessionTelemetryContext, *, frontier: FrontierSummary
) -> str:
    wf_name, _ = spend_mod.resolve_session_workflow_and_external_refs(
        ctx.session_dir, checkpoint_data=ctx.checkpoint_data
    )
    summary = analyze_node_velocity_and_roi(ctx, frontier=frontier, workflow_name=wf_name)
    if summary is None:
        return ""
    clauses: list[str] = []
    if summary.settled_p50_seconds is not None:
        clauses.append(
            f"p50 `{format_seconds(round(summary.settled_p50_seconds))}` across "
            f"{summary.empirical_node_count} empirical node(s)"
        )
    if summary.settled_since_primary_advance > 0:
        lag_dur = (
            f" over {format_seconds(round(summary.elapsed_since_primary_advance_seconds))}"
            if summary.elapsed_since_primary_advance_seconds is not None
            else ""
        )
        goal_lbl = ", external target unmet" if summary.has_unmet_external_goal else ""
        clauses.append(
            f"{summary.settled_since_primary_advance} settled since last primary advance"
            f"{lag_dur}{goal_lbl}"
        )
    if summary.recent_rows:
        recent_entries = [
            f"`#{row.exploration_id}` (`{row.status}`, "
            f"{format_seconds(round(row.duration_seconds))}, "
            f"{f'{format_usd(row.cost_usd)}/{format_token_count(row.total_tokens)} tok' if (row.cost_usd > 0 or row.total_tokens > 0) else '0 tok'} -> "
            f"{f'{mc.format_improvement_percent(row.gain_pct)} vs {row.parent_label}' if row.gain_pct is not None else ('mature (unmeasured)' if row.status == 'mature' and not row.has_valid_measurements else 'no gain')})"
            for row in summary.recent_rows
        ]
        clauses.append("recent ROI: " + ", ".join(recent_entries))
    if summary.high_burn_rows:
        drags = [
            f"`#{row.exploration_id}` ({format_seconds(round(row.duration_seconds))}, "
            f"{format_token_count(row.total_tokens)} tok, 0 evals)"
            for row in summary.high_burn_rows[:3]
        ]
        clauses.append("high-burn unqueued: " + ", ".join(drags))
    return f"- Node velocity & ROI: {'; '.join(clauses)}." if clauses else ""


def _format_inflight_expected_ambition_line(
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
        for mode in (resolve_inflight_item_eval_mode(ctx, eid),)
    ]
    if len(active) > 8:
        entries.append(f"+{len(active) - 8} more")
    return f"- In-flight expected-gain ambition (vs strongest parent): {'; '.join(entries)}."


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


# ------------------------------------------------------------------
# Pure local formatting primitives
# ------------------------------------------------------------------


def _format_shared_doc(file_path: Path, display_label: str, missing_note: str = "missing") -> str:
    if not file_path.is_file():
        return f"`{display_label}` {missing_note}"
    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        return f"`{display_label}` unreadable"
    line_n = len(raw_bytes.decode("utf-8", errors="replace").splitlines())
    return f"`{display_label}` ({line_n} lines, {len(raw_bytes) / 1024.0:.1f} KB)"


def _coerce_int(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int | float):
        return int(raw)
    return int(raw.strip()) if isinstance(raw, str) and raw.strip().lstrip("-").isdigit() else 0


def _coerce_optional_float(raw: object) -> float | None:
    if isinstance(raw, int | float) and not isinstance(raw, bool):
        return float(raw)
    return None
