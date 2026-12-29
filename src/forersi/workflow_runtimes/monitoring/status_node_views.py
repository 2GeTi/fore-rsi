# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Per-node inspection, role-mount, and live-seat pulse renderers for Screen-1 headers.

Consumes read-only snapshots (`telemetry_snapshot.py`), frontier summaries (`frontier_ledger.py`),
and pure diagnostic projections (`status_diagnostics.py`) to render:
  - inspected and 1-line folded settled node sections (including workspace numstat & `#0 -> #eid`
    cumulative manifests)
  - role-grouped skill/knowledge mount lines reconciled against on-disk `shared/` diagnostics
  - live in-flight member pulse lines and genuine-read/use proof clauses
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from forersi.agent_runtimes.usage.summary import format_token_count, format_usd
from forersi.utils.prompt_renderer import format_human_list
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes.evaluation import metrics as mc
from forersi.workflow_runtimes.evaluation.metrics import BASELINE_ID
from forersi.workflow_runtimes.monitoring.activity_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.monitoring.frontier_ledger import FrontierSummary
from forersi.workflow_runtimes.monitoring.status_diagnostics import (
    RoleMountGroup,
    analyze_node_grounding,
    resolve_inflight_item_eval_mode,
    resolve_item_eval_report_metadata,
    resolve_member_mounts,
    select_inspected_nodes,
    summarize_role_mounts_and_artifacts,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    SessionTelemetryContext,
    inspect_member_read_cursor,
)
from forersi.workflow_runtimes.workspaces.change_summary import (
    collect_item_numstat_lines,
    collect_item_workspace_deltas,
    resolve_cumulative_baseline_deltas,
    resolve_parent_exploration_item,
)
from forersi.workflow_runtimes.workspaces.diff_format import WORKSPACE_PATCH_FILENAME

__all__ = [
    "format_inspected_nodes_lines",
    "format_live_pulse_line",
    "format_member_mount_clause",
    "format_member_permission_tag",
    "format_skills_and_diagnostic_artifacts_line",
]

_OVERSIGHT_ROLE_NAMES = frozenset({"coordinator", "watchdog", "auditor", "checker", "verifier"})


def format_inspected_nodes_lines(
    ctx: SessionTelemetryContext,
    *,
    candidate_ids: Sequence[str],
    frontier: FrontierSummary,
    show_eval_pool: bool,
    include_spend: bool,
    pulses: Sequence[MemberInFlightPulse] = (),
    cache_disk_names: frozenset[str] = frozenset(),
    already_reviewed_settled_ids: Sequence[str] | set[str] | frozenset[str] = (),
    incremental_watchdog_turn: bool = False,
    verification_workspaces: Mapping[str, Path] | None = None,
) -> list[str]:
    """Render inspected candidate node details plus 1-line folded previously-reviewed settled nodes.

    Called by `status_header.build_status_header`. Pure read-only rendering over `ctx.pool`.
    When `include_spend=False`, strips spend/owner/grounding lines and appends `#0 -> #eid`
    cumulative workspace manifests plus warm/hot-reload `warm_state_hygiene` checks.
    """
    if ctx.pool is None:
        return []
    selection = select_inspected_nodes(
        ctx,
        candidate_ids=candidate_ids,
        pulses=pulses,
        already_reviewed_settled_ids=already_reviewed_settled_ids,
    )
    if not selection.inspected and not selection.folded_reviewed_settled:
        return []

    facets = [
        *(["spend"] if include_spend else []),
        *(["measurements"] if show_eval_pool else []),
        "raw file changes",
    ]
    out = [
        f"\n{'Nodes' if show_eval_pool else 'Candidates'} to inspect on disk ({format_human_list(facets)}):"
    ]
    root_base = ctx.items_by_id.get(BASELINE_ID)

    for item in selection.inspected:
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
        bp = selection.pulse_by_item.get(eid)
        default_owner = (
            f"{item.workgroup_name}/{item.explorer_name}"
            if item.workgroup_name and item.explorer_name
            else (item.explorer_name or "")
        )
        owner = (
            bp.member if bp is not None else selection.state_member_by_item.get(eid, default_owner)
        )
        node_sk_txt = ""
        if include_spend and (owner or ctx.session_skill_slugs or ctx.session_knowledge_slugs):
            profile = resolve_member_mounts(ctx, owner, pulse=bp)
            owner_tag = f", owner `{owner}`" if owner else ""
            spec_tag = f" ({profile.specialty})" if profile.specialty else ""
            custom_sk = (
                () if set(profile.skills) == set(ctx.session_skill_slugs) else profile.skills
            )
            custom_kb = (
                ()
                if set(profile.knowledge) == set(ctx.session_knowledge_slugs)
                else profile.knowledge
            )
            node_sk_txt = (
                f"{owner_tag}{spec_tag}"
                f"{format_member_mount_clause(ctx, custom_sk, custom_kb, prefix_mounted=True)}"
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
                g_line := _format_node_genuine_grounding_line(
                    ctx,
                    item,
                    owner_member=owner,
                    bound_pulse=bp,
                    cache_disk_names=cache_disk_names,
                )
            )
        ):
            out.append(g_line)

        if (
            show_eval_pool or item.measurements or item.prior_stage_evaluations
        ) and item.exploration_id:
            out.extend(
                _format_item_evaluation_log_lines(
                    ctx,
                    item,
                    eid=eid,
                    frontier=frontier,
                    include_spend=include_spend,
                )
            )

        out.extend(
            _format_item_workspace_diff_lines(
                ctx,
                item,
                eid=eid,
                root_base=root_base,
                ws_ovr=ws_ovr,
                include_spend=include_spend,
                incremental_watchdog_turn=incremental_watchdog_turn,
            )
        )

    if selection.folded_reviewed_settled:
        out.extend(
            _format_folded_settled_nodes_lines(
                ctx,
                selection.folded_reviewed_settled,
                include_spend=include_spend,
            )
        )
    return out


def format_skills_and_diagnostic_artifacts_line(ctx: SessionTelemetryContext) -> str:
    """Render per-role mounted skills and knowledge bases alongside on-disk `shared/` diagnostics.

    Called by `status_header.build_status_header` and `status_header.build_session_overview`.
    Returns an empty string when no skills, knowledge bases, or custom `shared/` artifacts exist.
    """
    summary = summarize_role_mounts_and_artifacts(ctx)
    if summary is None:
        return ""
    clauses: list[str] = []
    if summary.skill_groups:
        clauses.append(
            "role skill mounts: "
            + _format_role_mount_groups(
                summary.skill_groups,
                ctx.session_skill_slugs,
                all_sharded_threshold=3,
                sharded_preview_limit=4,
                all_flat_threshold=4,
                flat_preview_limit=5,
            )
        )
    elif ctx.session_skill_slugs:
        clauses.append(f"{len(ctx.session_skill_slugs)} session skill(s) snapshotted")

    if ctx.session_knowledge_slugs:
        if summary.knowledge_groups:
            clauses.append(
                "role knowledge mounts: "
                + _format_role_mount_groups(
                    summary.knowledge_groups,
                    ctx.session_knowledge_slugs,
                    all_sharded_threshold=2,
                    sharded_preview_limit=None,
                    all_flat_threshold=None,
                    flat_preview_limit=None,
                )
            )
        else:
            clauses.append(
                "snapshotted knowledge: " + ", ".join(f"`{k}`" for k in ctx.session_knowledge_slugs)
            )

    if summary.shared_artifacts:
        art_txt = ", ".join(
            f"`shared/{a.rel_path}` ({a.size_bytes / 1024.0:.1f} KB, updated {a.age_seconds}s ago)"
            for a in summary.shared_artifacts[:6]
        )
        more = (
            f", +{len(summary.shared_artifacts) - 6} more in `shared/`"
            if len(summary.shared_artifacts) > 6
            else ""
        )
        clauses.append(f"on-disk `shared/` diagnostic/harness artifacts: {art_txt}{more}")
    elif ctx.session_skill_slugs:
        clauses.append("on-disk `shared/` diagnostic/harness artifacts: none produced yet")
    return f"- Skill mounts and diagnostic artifacts on disk: {' | '.join(clauses)}."


def format_live_pulse_line(
    ctx: SessionTelemetryContext,
    p: MemberInFlightPulse,
    age_s: int | None,
    total_cached_entries: int,
) -> str:
    """Format one live in-flight member pulse line with tool counts, spend, and genuine-use proof.

    Called by `status_header.build_status_header` for each active member pulse.
    """
    its = ", ".join(f"`#{i}`" for i in p.item_ids) if p.item_ids else "none"
    profile = resolve_member_mounts(ctx, p.member, pulse=p)
    spec_txt = f"; specialty {profile.specialty!r}" if profile.specialty else ""
    perm_tag = format_member_permission_tag(p.role or "")
    perm_txt = f"; {perm_tag}" if perm_tag else ""
    mount_txt = format_member_mount_clause(
        ctx, profile.skills, profile.knowledge, sep="; ", prefix_mounted=True, show_empty=True
    )
    age_txt = f"{age_s}s in turn, " if age_s is not None else ""
    silent_txt = (
        f", silent streak {p.silent_tool_step_streak}" if p.silent_tool_step_streak >= 3 else ""
    )
    gen_txt = _format_pulse_genuine_use_clause(
        ctx,
        p,
        mounted_skills=profile.skills,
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


def format_member_permission_tag(role_name: str) -> str:
    """Return an explicit read-only boundary tag for roles prohibited from mutating candidate code.

    Called by `format_live_pulse_line` and `status_header.build_session_overview`.
    """
    low = role_name.strip().lower()
    if low == "experimenter":
        return "read-only candidate workspaces"
    if low in ("checker", "watchdog"):
        return "read-only"
    return ""


def format_member_mount_clause(
    ctx: SessionTelemetryContext,
    skills: Sequence[str],
    kbs: Sequence[str],
    *,
    sep: str = ", ",
    prefix_mounted: bool = False,
    show_empty: bool = False,
) -> str:
    """Format mounted `skills` and `knowledge` tags concisely.

    Called by `format_inspected_nodes_lines`, `format_live_pulse_line`, and
    `status_header.build_session_overview`.
    """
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


# ------------------------------------------------------------------
# Internal per-node and mount formatting helpers
# ------------------------------------------------------------------


def _format_item_evaluation_log_lines(
    ctx: SessionTelemetryContext,
    item: pool_mod.ExplorationItem,
    *,
    eid: str,
    frontier: FrontierSummary,
    include_spend: bool,
) -> list[str]:
    assert ctx.pool is not None
    meta = resolve_item_eval_report_metadata(ctx.pool, item)
    eff_parts = [
        *([f"execution_mode=`{meta.execution_mode}`"] if meta.execution_mode else []),
        *(
            [
                f"load {round(float(meta.startup_load_seconds or 0.0), 1):g}s / "
                f"eval {round(float(meta.active_eval_seconds or 0.0), 1):g}s"
            ]
            if (meta.startup_load_seconds is not None or meta.active_eval_seconds is not None)
            else []
        ),
        *([f"wall {tot_exp}s"] if (tot_exp := item.total_experiment_seconds()) > 0 else []),
    ]
    eff_hdr = f"; {', '.join(eff_parts)}" if eff_parts else ""
    if not item.measurements and not item.prior_stage_evaluations:
        exp_c = mc.format_declared_expected_vs_parents(
            item,
            ctx.items_by_id,
            frontier.baselines_by_key,
            evaluation_mode=resolve_inflight_item_eval_mode(ctx, eid),
            include_role_tag=True,
        )
        return [
            f"  - evaluation log: no measurements yet ({meta.command_count} cmd(s){eff_hdr}"
            f"{f'; declared expected: {exp_c}' if exp_c else ''})"
        ]

    warm_note = (
        " (warm/hot formal run: verify `warm_state_hygiene` receipt, zero residual cache hits, "
        "and output workload conservation in `artifacts/`)"
        if (not include_spend and meta.execution_mode in ("warm_reuse", "hot_reload"))
        else ""
    )
    out = [f"  - evaluation log ({meta.command_count} cmd(s){eff_hdr}){warm_note}:"]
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
                f"    * prior rung `{st.stage}` ({st.duration_seconds}s{mode_tag}{topo_tag}): "
                f"{', '.join(s_parts)}"
            )
    if eid != BASELINE_ID and (
        reconcile_rows := mc.format_node_expectation_reconciliation(
            item,
            ctx.items_by_id,
            frontier.baselines_by_key,
            exec_mode_override=meta.execution_mode or None,
            load_seconds_override=meta.startup_load_seconds,
            active_eval_seconds_override=meta.active_eval_seconds,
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
    return out


def _format_item_workspace_diff_lines(
    ctx: SessionTelemetryContext,
    item: pool_mod.ExplorationItem,
    *,
    eid: str,
    root_base: pool_mod.ExplorationItem | None,
    ws_ovr: Path | None,
    include_spend: bool,
    incremental_watchdog_turn: bool,
) -> list[str]:
    assert ctx.pool is not None
    eff_ws = ws_ovr or (Path(item.code_workspace_path) if item.code_workspace_path else None)
    has_patch = bool(
        item.exploration_id
        and ctx.pool.item_file(
            item.exploration_id, WORKSPACE_PATCH_FILENAME, name=item.name
        ).is_file()
    )
    if eff_ws is None and not has_patch:
        return []

    out = [
        "  " + ln
        for ln in collect_item_numstat_lines(
            ctx.pool,
            ctx.items_by_id,
            item,
            workspace_override=ws_ovr,
            include_unchanged_inventory=False,
        )
    ]
    if eid == BASELINE_ID:
        return out
    if not include_spend:
        basis_lbl, cum_deltas = resolve_cumulative_baseline_deltas(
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
            (p_item := resolve_parent_exploration_item(item, ctx.items_by_id))
            and p_item.exploration_id == BASELINE_ID
        )
        and eff_ws is not None
        and eff_ws.is_dir()
        and not (
            item.status == "retired"
            and not collect_item_workspace_deltas(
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
            for ln in collect_item_numstat_lines(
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
    return out


def _format_folded_settled_nodes_lines(
    ctx: SessionTelemetryContext,
    folded_reviewed_settled: Sequence[pool_mod.ExplorationItem],
    *,
    include_spend: bool,
) -> list[str]:
    assert ctx.pool is not None
    recent_folded = folded_reviewed_settled[-8:]
    older_count = len(folded_reviewed_settled) - len(recent_folded)
    older_note = f" (+{older_count} older in `{ctx.pool.directory}/`)" if older_count > 0 else ""
    out = [
        f"- Previously reviewed settled nodes (1-line folded; open `{ctx.pool.directory}/` "
        f"to re-inspect){older_note}:"
    ]
    for fit in recent_folded:
        feid = fit.exploration_id or "?"
        if feid == BASELINE_ID:
            diff_tag = "baseline"
        else:
            f_deltas = collect_item_workspace_deltas(ctx.pool, ctx.items_by_id, fit)
            diff_tag = (
                f"+{sum(a for _, a, _ in f_deltas)}/-{sum(r for _, _, r in f_deltas)}L "
                f"across {len(f_deltas)}f"
                if f_deltas
                else "+0/-0"
            )
        f_nu = ctx.usage.by_node.get(feid)
        cost_tag = (
            f", {format_usd(f_nu.cost_usd)}" if include_spend and f_nu and f_nu.cost_usd > 0 else ""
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
        out.append(f"  - `#{feid}` (`{fit.status}`, {diff_tag}{cost_tag}): {fit.name} — {note_tag}")
    return out


def _format_node_genuine_grounding_line(
    ctx: SessionTelemetryContext,
    item: pool_mod.ExplorationItem,
    *,
    owner_member: str,
    bound_pulse: MemberInFlightPulse | None,
    cache_disk_names: frozenset[str],
) -> str:
    owner_cursor = (
        bound_pulse if bound_pulse is not None else inspect_member_read_cursor(ctx, owner_member)
    )
    grounding = analyze_node_grounding(
        ctx,
        item,
        owner_member=owner_member,
        bound_pulse=bound_pulse,
        owner_cursor=owner_cursor,
        cache_disk_names=cache_disk_names,
    )
    clauses: list[str] = []
    if grounding.declared_external_ref_count:
        ref_bits = [f"{grounding.declared_external_ref_count} declared"]
        if grounding.opened_external_refs:
            ref_bits.append(
                "opened: " + ", ".join(f"`{r}`" for r in grounding.opened_external_refs[:3])
            )
        if grounding.cached_unopened_external_refs:
            ref_bits.append(
                "in `cache/` without owner read: "
                + ", ".join(f"`{r}`" for r in grounding.cached_unopened_external_refs[:3])
            )
        if grounding.unverified_external_refs:
            ref_bits.append(
                "unverified: " + ", ".join(f"`{r}`" for r in grounding.unverified_external_refs[:3])
            )
        clauses.append(f"`external_refs` ({'; '.join(ref_bits)})")
    if grounding.has_cursor:
        if grounding.knowledge_articles_read:
            clauses.append(
                "opened `knowledge/`: "
                + ", ".join(f"`{k}`" for k in grounding.knowledge_articles_read[:3])
            )
        elif ctx.available_knowledge_articles_count > 0:
            clauses.append(f"opened 0/{ctx.available_knowledge_articles_count} `knowledge/` cards")
        if grounding.owner_skills_total:
            sk_tail = (
                f" ({', '.join(f'`{s}`' for s in grounding.owner_skills_read[:3])})"
                if grounding.owner_skills_read
                else ""
            )
            clauses.append(
                f"owner opened {len(grounding.owner_skills_read)}/{grounding.owner_skills_total} "
                f"mounted `SKILL.md`{sk_tail}"
            )
        if grounding.custom_shared_total:
            sh_tail = (
                f" ({', '.join(f'`{a}`' for a in grounding.custom_shared_read[:3])})"
                if grounding.custom_shared_read
                else ""
            )
            clauses.append(
                f"owner read {len(grounding.custom_shared_read)}/{grounding.custom_shared_total} "
                f"custom `shared/` diagnostic file(s){sh_tail}"
            )
        if grounding.diagnostic_commands_run:
            clauses.append(
                "owner executed diagnostic/skill script(s): "
                + ", ".join(f"`{d}`" for d in grounding.diagnostic_commands_run[:3])
            )
    return f"  - grounding & genuine-use proof: {'; '.join(clauses)}" if clauses else ""


def _format_pulse_genuine_use_clause(
    ctx: SessionTelemetryContext,
    pulse: MemberInFlightPulse,
    *,
    mounted_skills: tuple[str, ...],
    total_cached_entries: int,
) -> str:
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
        bits.append(
            f"independent ext search/fetch: {pulse.external_research_calls + pulse.external_fetch_commands}"
        )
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


def _format_role_mount_groups(
    groups: Sequence[RoleMountGroup],
    session_defaults: tuple[str, ...],
    *,
    all_sharded_threshold: int,
    sharded_preview_limit: int | None,
    all_flat_threshold: int | None,
    flat_preview_limit: int | None,
) -> str:
    defaults_set = set(session_defaults)
    parts: list[str] = []
    for group in groups:
        if group.is_sharded:
            bits: list[str] = []
            for sn, slugs in group.seat_assignments[:6]:
                if (
                    defaults_set
                    and set(slugs) == defaults_set
                    and len(slugs) > all_sharded_threshold
                ):
                    bits.append(f"`{sn}`=all {len(slugs)}")
                elif slugs:
                    shown = slugs[:sharded_preview_limit] if sharded_preview_limit else slugs
                    more = (
                        f" (+{len(slugs) - sharded_preview_limit})"
                        if sharded_preview_limit and len(slugs) > sharded_preview_limit
                        else ""
                    )
                    bits.append(f"`{sn}`=[{', '.join(f'`{s}`' for s in shown)}{more}]")
                else:
                    bits.append(f"`{sn}`=none")
            if len(group.seat_assignments) > 6:
                bits.append(f"+{len(group.seat_assignments) - 6} more")
            parts.append(f"{group.role} (sharded: {', '.join(bits)})")
        else:
            slugs = group.all_slugs
            if not slugs:
                parts.append(f"{group.role}: none")
            elif (
                all_flat_threshold is not None
                and group.covers_all_session_defaults
                and len(slugs) > all_flat_threshold
            ):
                parts.append(
                    f"{group.role}: all {len(slugs)} ({', '.join(f'`{s}`' for s in slugs[:3])}, ...)"
                )
            else:
                shown = slugs[:flat_preview_limit] if flat_preview_limit else slugs
                more = (
                    f" (+{len(slugs) - flat_preview_limit} more)"
                    if flat_preview_limit and len(slugs) > flat_preview_limit
                    else ""
                )
                parts.append(f"{group.role}: {', '.join(f'`{s}`' for s in shown)}{more}")
    return "; ".join(parts)
