# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Multi-anchor frontier analysis, parent-relative net gains, and falsified dead-end triples.

Pure analytical projections over `ExplorationItem` collections and external reference landmarks,
with zero dependency on live pulse monitors or audience-specific Screen-1 formatters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes.evaluation import metrics as mc
from forersi.workflow_runtimes.evaluation.metrics import (
    BASELINE_ID,
    AnchorDelta,
    ComparisonKey,
    MeasuredBaseline,
    evaluate_landmark_gaps,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, task_state
from forersi.workflow_runtimes.exploration_pool.task_state import ReferenceLandmark
from forersi.workflow_runtimes.knowledge.shared_docs import SHARED_DIR_NAME

__all__ = [
    "FrontierSummary",
    "best_node_net_gain_vs_strongest_parent",
    "build_unabsorbed_frontier_nodes_line",
    "extract_dead_end_triples",
    "format_recent_promotions_clause",
    "summarize_frontier_ledger",
]


@dataclass(frozen=True, slots=True)
class FrontierSummary:
    """Immutable multi-anchor frontier leaderboard summary and baseline index."""

    rows: tuple[str, ...]
    baselines_by_key: dict[ComparisonKey, MeasuredBaseline]
    has_unmet_milestone: bool


def summarize_frontier_ledger(
    items: Sequence[ExplorationItem],
    *,
    landmarks: Sequence[ReferenceLandmark] = (),
    session_directory: Path | None = None,
    latest_revision: Mapping[str, object] | None = None,
    max_inline_series: int | None = None,
) -> FrontierSummary:
    """Summarize comparable `(condition, metric)` series against `#0` and external landmarks.

    Called by `status_header` audience builders (`build_status_header`, `build_session_overview`,
    and `build_screen1_hot_index`). Returns an immutable `FrontierSummary` ranking primary and
    landmark-matched series first, truncating secondary diagnostics when `max_inline_series` is
    exceeded, and appending heads-ups for untested external floors or cloned `cache/repos/`.
    Pure read-only analysis with zero disk mutations.
    """
    item_list = list(items)
    if not item_list:
        return FrontierSummary(
            rows=("- No exploration nodes have been registered in the pool yet.",),
            baselines_by_key={},
            has_unmet_milestone=False,
        )

    baseline_index, raw_groups = mc.group_measurements(item_list, include_stage_history=False)
    groups = mc.comparable_groups(item_list, raw_groups)
    base_settled = any(
        it.exploration_id == BASELINE_ID and it.status in ("mature", "retired") for it in item_list
    )
    settled_nb = [
        it
        for it in item_list
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    n_set = len(settled_nb)
    primary_pairs: set[tuple[str, str]] = set()
    mature_valid_conds: set[str] = set()
    canonical_conds_by_id: dict[str, set[str]] = {}
    checker_rejected_ids: set[str] = set()
    for it in item_list:
        if it.exploration_id is not None:
            canonical_conds_by_id[it.exploration_id] = set(
                pool_mod.canonical_valid_conditions(it.measurements)
            )
            if it.status == "rejected" or (it.status == "retired" and it.checker_name is not None):
                checker_rejected_ids.add(it.exploration_id)
        if it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES or it.status == "mature":
            for tm in it.target_metrics:
                primary_pairs.add((tm.condition, tm.metric))
        if it.status == "mature":
            mature_valid_conds.update(pool_mod.canonical_valid_conditions(it.measurements))

    ranked_rows: list[tuple[tuple[int, int, int], str]] = []
    heads_up: list[str] = []
    baselines: dict[ComparisonKey, MeasuredBaseline] = {}
    has_unmet = False
    mature_cond_seen: dict[str, int] = {}

    for idx, (key, observations) in enumerate(groups.items()):
        base = mc.comparison_baseline(observations, baseline_index)
        if base is not None:
            baselines[key] = base
        is_scoped_only_series = bool(observations) and all(
            bool(o.measurement.scope) and o.measurement.scope.strip().lower() != "global"
            for o in observations
            if o.measurement.value is not None
        )
        valid_only = [
            o
            for o in observations
            if o.is_mature
            and o.measurement.status == "valid"
            and o.measurement.value is not None
            and (
                is_scoped_only_series
                or (
                    o.measurement.condition in canonical_conds_by_id.get(o.exploration_id, ())
                    and (
                        not o.measurement.scope
                        or o.measurement.scope.strip().lower() == "global"
                    )
                )
            )
        ]
        baseline_valid = [
            o
            for o in observations
            if o.exploration_id == BASELINE_ID
            and o.exploration_id not in checker_rejected_ids
            and o.measurement.status == "valid"
            and o.measurement.value is not None
            and (
                is_scoped_only_series
                or (
                    o.measurement.condition in canonical_conds_by_id.get(o.exploration_id, ())
                    and (
                        not o.measurement.scope
                        or o.measurement.scope.strip().lower() == "global"
                    )
                )
            )
        ]
        mature_or_base_ref = [
            o
            for o in observations
            if (o.is_mature or o.exploration_id == BASELINE_ID)
            and o.exploration_id not in checker_rejected_ids
            and o.measurement.status == "reference"
            and o.measurement.value is not None
        ]
        cand_obs = valid_only or baseline_valid or mature_or_base_ref
        if not cand_obs:
            g0 = evaluate_landmark_gaps(key, None, landmarks)
            if g0.strongest_floor is not None or any(
                lm.kind == "leaderboard_target" for lm in g0.matched_landmarks
            ):
                has_unmet = True
            continue

        cond, metric, unit, direction = key
        sign = 1.0 if direction == "higher" else -1.0
        best_obs = max(cand_obs, key=lambda o: sign * float(o.measurement.value or 0.0))
        best_val = float(best_obs.measurement.value or 0.0)
        usuf = f" {unit}" if unit else ""
        if best_obs.measurement.status == "reference":
            best_tag = " (reference stage)"
        elif not best_obs.is_mature and best_obs.exploration_id == BASELINE_ID:
            best_tag = " (pending confirmation)"
        else:
            best_tag = ""
        gain_txt = ""
        base_txt = "not measured on #0" if base_settled else "pending #0"
        if base is not None:
            base_txt = (
                f"{mc.format_landmark_number(base.value)}{usuf} on #{base.source.exploration_id}"
            )
            if (
                best_obs.exploration_id != BASELINE_ID
                and (gain := mc.improvement_percent(best_obs.measurement, base)) is not None
            ):
                gain_txt = (
                    f" ({mc.format_improvement_percent(gain)} vs #{base.source.exploration_id})"
                )

        gaps = evaluate_landmark_gaps(key, best_val, landmarks)
        if any(
            d.is_behind
            and d.anchor.kind in ("oss_floor", "official_reference", "leaderboard_target")
            for d in gaps.all_deltas
        ):
            has_unmet = True
        clauses = [
            f"#0 baseline is {base_txt}",
            f"current best is {mc.format_landmark_number(best_val)}{usuf} on #{best_obs.exploration_id}{best_tag}{gain_txt}",
            *(_format_anchor_delta(d, floor_source=True) for d in gaps.all_deltas),
        ]
        row_text = f"- `{cond}` / `{metric}` ({direction} is better): {'; '.join(clauses)}."
        is_mature_valid_lead = False
        if cond in mature_valid_conds and mature_cond_seen.get(cond, 0) < 2:
            mature_cond_seen[cond] = mature_cond_seen.get(cond, 0) + 1
            is_mature_valid_lead = True
        if gaps.matched_landmarks or (cond, metric) in primary_pairs or is_mature_valid_lead:
            tier = 0
        elif base is not None:
            tier = 1
        else:
            tier = 2
        advanced_rank = 0 if best_obs.exploration_id != BASELINE_ID else 1
        ranked_rows.append(((tier, advanced_rank, idx), row_text))

        if gaps.vs_floor is not None and gaps.vs_floor.is_behind:
            flm = gaps.vs_floor.anchor
            src_note = ""
            if flm.source_ref:
                cited = mc.count_nodes_referencing_token(settled_nb, flm.source_ref)
                src_note = (
                    f", `{flm.source_ref}` cited by {cited}/{n_set} settled nodes without parity or Checker disproof"
                    if cited > 0
                    else f", `{flm.source_ref}` cited by 0/{n_set} settled nodes"
                )
            heads_up.append(
                f"  - Heads-up (untested_stronger_floor on `{cond} / {metric}`): external floor `{flm.label}` "
                f"({mc.format_landmark_number(flm.value)}{usuf}) leads #{best_obs.exploration_id} "
                f"({gaps.vs_floor.format_delta_only()}{src_note})."
            )
        elif unmet_t := [
            d for d in gaps.all_deltas if d.anchor.kind == "leaderboard_target" and d.is_behind
        ]:
            t_txt = ", ".join(
                d.format_clause(include_label=True, include_source=False, is_zh=False)
                for d in unmet_t
            )
            heads_up.append(
                f"  - Heads-up (unmet_leaderboard_target on `{cond} / {metric}`): #{best_obs.exploration_id} "
                f"({mc.format_landmark_number(best_val)}{usuf}) trails {t_txt}."
            )

    if (
        max_inline_series is not None
        and max_inline_series > 0
        and len(ranked_rows) > max_inline_series
    ):
        tier0_count = sum(1 for (t, _, _), _ in ranked_rows if t == 0)
        keep_limit = max(max_inline_series, tier0_count)
        if len(ranked_rows) > keep_limit:
            selected = sorted(ranked_rows, key=lambda r: r[0])[:keep_limit]
            selected.sort(key=lambda r: r[0][2])
            omitted_n = len(ranked_rows) - len(selected)
            brief_lbl = (
                f"`{(session_directory / pool_mod.EXPLORATIONS_DIR_NAME / mc.FRONTIER_BRIEF_FILENAME).resolve()}`"
                if session_directory is not None
                else f"`{pool_mod.EXPLORATIONS_DIR_NAME}/{mc.FRONTIER_BRIEF_FILENAME}`"
            )
            rows = [txt for _, txt in selected]
            rows.append(
                f"- (+{omitted_n} secondary diagnostic `(condition, metric)` series recorded in {brief_lbl})"
            )
        else:
            rows = [txt for _, txt in ranked_rows]
    else:
        rows = [txt for _, txt in ranked_rows]

    rows.extend(heads_up)
    if session_directory is not None:
        from forersi.workflow_runtimes.monitoring.telemetry_snapshot import resolve_cache_subdirs

        repos_dir = resolve_cache_subdirs(session_directory)[1]
    else:
        repos_dir = None
    if session_directory is not None and repos_dir is not None and repos_dir.is_dir():
        local_cache = repos_dir.resolve().is_relative_to(session_directory.resolve())
        c_parts = [lm.source_ref for lm in landmarks if lm.source_ref]
        if (p := session_directory / SHARED_DIR_NAME / "target_profile.md").is_file():
            with suppress(OSError, UnicodeError):
                c_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
        corpus_low = "\n".join(c_parts).lower()
        if local_cache or corpus_low.strip():
            rev = (
                latest_revision
                if latest_revision is not None
                else task_state.read_latest_task_revision(session_directory)
            )
            env_m = rev.get("environment_variables") if isinstance(rev, Mapping) else None
            ro_envs = {
                Path(v.strip()).name.lower()
                for v in (env_m.values() if isinstance(env_m, Mapping) else ())
                if isinstance(v, str) and v.strip()
            }
            settled_hw = [
                it
                for it in item_list
                if it.status in ("mature", "retired")
                and not pool_mod.is_unprobed_draft_retirement(it)
            ]
            repos = [
                entry.name
                for entry in sorted(_safe_iterdir(repos_dir), key=lambda p: p.name)
                if entry.is_dir()
                and not (low := entry.name.lower()).startswith(".")
                and low not in ro_envs
                and not ("__" not in low and session_directory.name.lower().startswith(f"{low}-"))
                and (toks := mc.build_reference_match_tokens(entry.name))
                and (
                    local_cache
                    or f"cache/repos/{low}" in corpus_low
                    or ("__" in entry.name and any(t in corpus_low for t in toks))
                )
                and mc.count_nodes_referencing_token(settled_hw, entry.name) == 0
            ]
            if repos:
                rows.append(
                    f"- Heads-up (untested_stronger_floor in `cache/repos/`): cloned repo(s) "
                    f"{', '.join(f'`{r}`' for r in repos[:6])} have 0/{n_set} settled evaluations."
                )
    return FrontierSummary(
        rows=tuple(rows)
        if rows
        else ("- No valid comparable measurements have been recorded yet.",),
        baselines_by_key=baselines if rows else {},
        has_unmet_milestone=has_unmet,
    )


def extract_dead_end_triples(
    items: Sequence[ExplorationItem],
    items_by_id: Mapping[str, ExplorationItem],
    *,
    limit: int = 5,
) -> list[str]:
    """Extract compact `(mechanism/route | blocking physical premise | measured outcome/#ID)` triples.

    Called by `build_screen1_hot_index`, `reporting/frontier_brief.py`, and `explorer_driver.py`
    to share verified falsified dead ends without prose bloat. Pure computation with zero side effects.
    """
    triples: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    for item in reversed(items):
        eid = item.exploration_id or ""
        if not eid or eid == BASELINE_ID or item.status != "retired" or item.reused_from:
            continue
        key = (eid, " ".join(item.name.split()).lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)
        mech = item.mechanism_family.strip() or " ".join(item.name.split())
        raw_premise = " ".join(
            (
                item.branch_stop_reason
                or item.analysis_summary
                or item.experiment_summary
                or "retired"
            ).split()
        )
        premise = (raw_premise[:137].rstrip() + "...") if len(raw_premise) > 140 else raw_premise
        measured_bits: list[str] = []
        for m in item.measurements[:2]:
            if m.value is None:
                continue
            usuf = f" {m.unit}" if m.unit else ""
            p_sum = mc.resolve_parent_metric_anchors(
                item, mc.comparison_key(m), items_by_id, same_run_controls=m.parents
            )
            if (sp := p_sum.strongest_parent) is not None:
                delta_str = mc.format_landmark_number(m.value - sp.value, signed=True)
                measured_bits.append(
                    f"{m.condition}/{m.metric}={mc.format_landmark_number(m.value)}{usuf} "
                    f"({delta_str} vs #{sp.resolved_id})"
                )
            else:
                measured_bits.append(
                    f"{m.condition}/{m.metric}={mc.format_landmark_number(m.value)}{usuf}"
                )
        outcome = (
            "; ".join(measured_bits)
            if measured_bits
            else (
                "unprobed draft abandoned"
                if pool_mod.is_unprobed_draft_retirement(item)
                else (
                    "local `<15s` probe disproof"
                    if pool_mod.is_zero_hardware_local_retirement(item)
                    else "retired without valid gain"
                )
            )
        )
        triples.append(f"- `#{eid}` (`{mech[:72]}`) | Premise: {premise} | Outcome: {outcome}")
        if len(triples) >= limit:
            break
    triples.reverse()
    return triples


def format_recent_promotions_clause(
    mature_candidates: Sequence[ExplorationItem],
    items_by_id: Mapping[str, ExplorationItem],
    frontier: FrontierSummary,
) -> str:
    """Format the latest mature nodes' net gains relative to each node's strongest parent.

    Called by `build_screen1_hot_index` to show recent trunk progress across `mature` nodes.
    Pure computation with zero side effects.
    """
    entries: list[str] = []
    for it in mature_candidates[-5:]:
        ieid = it.exploration_id or "?"
        valid_conds = set(pool_mod.canonical_valid_conditions(it.measurements))
        prim = next(
            (
                m
                for m in it.measurements
                if m.condition in valid_conds and m.status == "valid" and m.value is not None
            ),
            None,
        ) or next(
            (m for m in it.measurements if m.status == "valid" and m.value is not None),
            None,
        )
        is_ref = False
        if prim is None:
            prim = next(
                (m for m in it.measurements if m.status == "reference" and m.value is not None),
                None,
            )
            is_ref = prim is not None
        if prim is None or prim.value is None:
            entries.append(f"#{ieid} (unmeasured)")
            continue
        usuf = f" {prim.unit}" if prim.unit else ""
        p_sum = mc.resolve_parent_metric_anchors(
            it,
            mc.comparison_key(prim),
            items_by_id,
            same_run_controls=prim.parents,
            allow_reference=is_ref,
            candidate_is_reference=is_ref,
        )
        if (sp := p_sum.strongest_parent) is not None:
            rval = sp.value
            r_lbl = (
                f"strongest parent #{sp.resolved_id}"
                if len(p_sum.anchors) > 1
                else f"#{sp.resolved_id}"
            )
        elif (fb := frontier.baselines_by_key.get(mc.comparison_key(prim))) is not None:
            rval, r_lbl = fb.value, f"#{fb.source.exploration_id}"
        else:
            rval, r_lbl = None, f"#{BASELINE_ID}"
        ref_suffix = " (screen)" if is_ref else ""
        v_txt = f"{mc.format_landmark_number(prim.value)}{usuf}{ref_suffix}"
        if rval is None:
            entries.append(f"#{ieid} {v_txt}")
        else:
            pct = mc.relative_improvement_percent(prim, rval, allow_reference=is_ref)
            p_txt = f" / {mc.format_improvement_percent(pct)}" if pct is not None else ""
            entries.append(
                f"#{ieid} {v_txt} ({mc.format_landmark_number(prim.value - rval, signed=True)}"
                f"{usuf}{p_txt} vs {r_lbl})"
            )
    return ", ".join(entries) or "none yet"


def best_node_net_gain_vs_strongest_parent(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    frontier: FrontierSummary,
) -> tuple[float | None, str]:
    """Return `(best_relative_improvement_pct, parent_label)` for `item` across valid/reference runs.

    Called by node velocity and token-ROI analysis in `status_diagnostics.py`.
    Evaluates canonical global `valid` conditions first and preserves `allow_reference` parity for screen-only runs.
    """
    valid_ms = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    pool_ms = valid_ms or [
        m for m in item.measurements if m.status == "reference" and m.value is not None
    ]
    best_pct: float | None = None
    best_lbl = ""
    canonical_conds = set(pool_mod.canonical_valid_conditions(item.measurements))
    for m in sorted(pool_ms, key=lambda x: 0 if x.condition in canonical_conds else 1):
        if m.value is None:
            continue
        is_ref = m.status == "reference"
        ckey = mc.comparison_key(m)
        p_sum = mc.resolve_parent_metric_anchors(
            item,
            ckey,
            items_by_id,
            same_run_controls=m.parents,
            allow_reference=is_ref,
            candidate_is_reference=is_ref,
        )
        if (sp := p_sum.strongest_parent) is not None:
            rval, rlbl = sp.value, f"#{sp.resolved_id}"
        elif (fb := frontier.baselines_by_key.get(ckey)) is not None:
            rval, rlbl = fb.value, f"#{fb.source.exploration_id}"
        else:
            continue
        pct = mc.relative_improvement_percent(m, rval, allow_reference=is_ref)
        if pct is not None and (best_pct is None or pct > best_pct):
            best_pct = pct
            best_lbl = f"{rlbl}{' (screen)' if is_ref else ''}"
    return best_pct, best_lbl


def build_unabsorbed_frontier_nodes_line(items: Sequence[ExplorationItem]) -> str:
    """Format unabsorbed `mature` branches and reusable `retired` assets outside trunk.

    Called by `build_screen1_hot_index` and evaluation pipeline formatters in `status_header.py`.
    Returns an empty string when every unabsorbed asset is already absorbed into the primary trunk.
    """
    unabsorbed = pool_mod.find_unabsorbed_frontier_nodes(items)
    if not unabsorbed.has_any:
        return ""
    parts: list[str] = []
    if unabsorbed.unabsorbed_mature:
        parts.append(
            "unabsorbed mature: "
            + ", ".join(
                f"`#{it.exploration_id}` ({it.name})" for it in unabsorbed.unabsorbed_mature[:6]
            )
        )
    if unabsorbed.reusable_retired:
        parts.append(
            "reusable retired: "
            + ", ".join(
                f"`#{it.exploration_id}` ({it.name}: {'; '.join(it.reusable_contributions[:2])})"
                for it in unabsorbed.reusable_retired[:5]
            )
        )
    return (
        f"- Unabsorbed frontier nodes outside trunk `#{unabsorbed.primary_leader_id}` "
        f"(absorb via `parent_exploration_ids`): {'; '.join(parts)}."
    )


# ------------------------------------------------------------------
# Internal anchor and filesystem helpers
# ------------------------------------------------------------------


def _format_anchor_delta(delta: AnchorDelta, *, floor_source: bool = False) -> str:
    is_tb, is_fl = delta.anchor.kind == "theoretical_bound", delta.role == "floor"
    prefix = (
        "vs external floor "
        if is_fl
        else ("vs theoretical bound " if is_tb else "vs leaderboard target ")
    )
    return prefix + delta.format_clause(
        include_label=True, include_source=floor_source and is_fl, is_zh=False
    )


def _safe_iterdir(directory: Path) -> list[Path]:
    with suppress(OSError):
        return list(directory.iterdir())
    return []
