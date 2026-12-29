# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Full-lifecycle `0..N` multi-role empirical and blind-spot dossier builder for `live` and `distill`."""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.usage.saved_transcript import (
    discover_saved_members,
    list_saved_member_transcript_files,
    workgroup_order,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.evaluation.report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    compute_settled_since_primary_advance,
    format_knowledge_ref_label,
    is_unprobed_draft_retirement,
    resolve_item_knowledge_refs,
    summarize_research_grounding,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_authorized_public_ref_roots,
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
)
from forersi.workflow_runtimes.knowledge.publication import validate_knowledge_tree
from forersi.workflow_runtimes.knowledge.shared_docs import (
    list_cached_corpus_entries,
    list_cached_literature_stubs,
)
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeStore,
    discover_effective_session_knowledge_roots,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    resolve_session_workflow_and_external_refs,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import resolve_cache_subdirs
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspaces.diff_format import (
    WORKSPACE_PATCH_FILENAME,
    summarize_artifacts_inventory,
)

__all__ = [
    "collect_settled_empirical_node_ids",
    "write_empirical_dossier",
]

_KNOWLEDGE_CARD_MENTION_RE = re.compile(
    r"(?:knowledge/|\.\./[a-z0-9-]+/[a-z0-9-]+\.md|\b(?!shared/|explorations/|workspaces/)[a-z0-9-]+/[a-z0-9-]+\.md\b)",
    re.IGNORECASE,
)
_LIVE_RECENT_MATURE_INDEX_LIMIT = 6
_LIVE_RECENT_OTHER_INDEX_LIMIT = 8
_LIVE_TRANSCRIPT_MEMBERS_PER_WORKGROUP = 8


def collect_settled_empirical_node_ids(
    items: Sequence[ExplorationItem],
    *,
    include_reused: bool = False,
) -> list[str]:
    """Return ordered non-baseline settled empirical node IDs (`mature` or substantive `retired`).

    Called by `AttachedKnowledgeLiveSidecar.maybe_curate` and standalone
    `SidecarKnowledgeLiveWorkflow.run_lead_subflow`. Counts both hardware-measured settlements and
    substantive local-probe falsifications (`has_experiment=False` backed by probe/counter-evidence)
    while ignoring unprobed throwaway draft cancellations. Excludes `--reference` imported nodes
    (`item.reused_from is not None`) by default so adopted historical anchors stay in full `0..N`
    dossiers via `write_empirical_dossier` without triggering a false Turn-1 live curation pass
    before new empirical nodes settle in the active session.
    """
    settled_ids: list[str] = []
    for item in items:
        eid = (item.exploration_id or "").strip()
        if not eid or eid == BASELINE_ID:
            continue
        if not include_reused and item.reused_from is not None:
            continue
        if item.status == "mature" or (
            item.status == "retired" and not is_unprobed_draft_retirement(item)
        ):
            settled_ids.append(eid)
    return settled_ids


def write_empirical_dossier(
    output_path: Path,
    *,
    target_sessions: Sequence[Path],
    target_knowledge_dir: Path,
    focus_node_ids: Sequence[str] = (),
    processed_node_ids: Sequence[str] = (),
    scout_triggers: Sequence[str] = (),
    scout_focuses: Sequence[str] = (),
    mode_label: str = "live",
) -> tuple[Path, tuple[Path, ...]]:
    """Materialize a `0..N` multi-role empirical and blind-spot dossier on disk.

    Called by `SidecarKnowledgeLiveWorkflow` and `SidecarKnowledgeDistillWorkflow` before launching
    a `knowledge-1` turn so `knowledge-1` and `sidecar-checker` inspect complete `0..N` trajectories
    across `Explorer`, `Experimenter`, `Checker`, and `Watchdog` alongside raw `artifacts/`, full
    owning workspace modules, and `SharedCache` primary-source coverage gaps.
    """
    focus_set = {nid.strip() for nid in focus_node_ids if nid.strip()}
    processed_set = {nid.strip() for nid in processed_node_ids if nid.strip()} - focus_set
    clean_triggers = list(dict.fromkeys(trig.strip() for trig in scout_triggers if trig.strip()))
    clean_focuses = list(
        dict.fromkeys(" ".join(foc.split()) for foc in scout_focuses if foc and foc.strip())
    )
    evidence_roots: list[Path] = []
    if target_knowledge_dir.exists():
        evidence_roots.append(target_knowledge_dir.resolve())

    existing_cards = ()
    if (target_knowledge_dir / "index.md").is_file():
        with suppress(OSError, ValueError):
            existing_cards = validate_knowledge_tree(target_knowledge_dir)

    lines: list[str] = [
        f"# Full-Lifecycle `0..N` Empirical & Blind-Spot Dossier (`{mode_label}`)",
        "",
        f"- Target knowledge directory: `{target_knowledge_dir.resolve()}` "
        f"(existing index: `{(target_knowledge_dir / 'index.md').resolve()}`, "
        f"`{len(existing_cards)}` validated card(s))",
        "- Verification rule: treat every `record.md` narrative, `target_profile.md` note, external "
        "paper/README claim, and existing knowledge card as a conditioned hypothesis. Cross-check "
        "all numbers, domain rules, and negative conclusions against complete owning workspace "
        "source modules, raw `artifacts/`, `experiment_report.json`, unpacked primary sources in "
        "`cache/{repos,literature}/`, and executed `< 15 s` local probes before writing or revising "
        "any 9-section card, keeping failures under specific implementations, tables, or heuristic "
        "budgets conditional rather than declaring universal permanent dead walls.",
    ]
    if focus_set:
        ordered_focus = ", ".join(f"`#{nid}`" for nid in focus_node_ids if nid.strip())
        lines.append(f"- Newly settled empirical batch triggering Duty-1 curation: {ordered_focus}")
    if clean_triggers:
        lines.append(
            "- Bounded proactive scouting triggers active on this turn (Duty 2): "
            + "; ".join(clean_triggers)
        )
    if clean_focuses:
        lines.append(
            "- Explicit blind-spot scouting focus requested by `Watchdog` / `Coordinator`: "
            + " | ".join(clean_focuses)
        )

    for raw_session in target_sessions:
        session_dir = raw_session.expanduser().resolve()
        if not session_dir.is_dir():
            continue
        evidence_roots.append(session_dir)
        lit_dir, repos_dir = resolve_cache_subdirs(session_dir)
        for cache_sub in (lit_dir, repos_dir):
            if cache_sub.is_dir() and cache_sub.resolve() not in evidence_roots:
                evidence_roots.append(cache_sub.resolve())

        lines.extend(
            [
                "",
                f"## Session `{session_dir.name}` (`{session_dir}`)",
                "",
                "### Shared Context & Primary Cache Roots",
            ]
        )
        for rel_shared in (
            "shared/operator_intent.md",
            "shared/target_profile.md",
            "shared/codebase_hotspots.md",
            "shared/experiment_runbook.md",
            "shared/reference_landmarks.json",
            "explorations/frontier_brief.md",
        ):
            candidate = session_dir / rel_shared
            if candidate.is_file():
                lines.append(f"- `{rel_shared}`: `{candidate.resolve()}`")
        archive_root = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "reference_shared_archive"
        if archive_root.is_dir():
            archived_profiles = sorted(archive_root.glob("*/target_profile.md"))
            if archived_profiles:
                lines.append(
                    "- Archived `--reference` profiles (read-only context): "
                    + ", ".join(f"`{p.resolve()}`" for p in archived_profiles[:4])
                )
        mounted_kb_roots = discover_effective_session_knowledge_roots(session_dir)
        active_mounted_indexes = (
            KnowledgeStore(session_dir, package_roots=mounted_kb_roots).active_package_index_paths()
            if mounted_kb_roots
            else []
        )
        if active_mounted_indexes:
            lines.append(
                "- Mounted read-only knowledge package indexes (inspect before scouting so new cards target uncovered gaps): "
                + ", ".join(
                    f"`{idx_path.parent.name}` (`{idx_path.resolve()}`)"
                    for idx_path in active_mounted_indexes
                )
            )
        lit_entries, repo_entries = list_cached_corpus_entries(
            literature_dir=lit_dir,
            repos_dir=repos_dir,
            session_dir=session_dir,
        )
        lit_stubs = list_cached_literature_stubs(lit_dir, session_dir=session_dir)
        for label, cdir, valid_entries in (
            ("Literature cache", lit_dir, lit_entries),
            ("Repository cache", repos_dir, repo_entries),
        ):
            entries = [p.name for p in valid_entries]
            preview = ", ".join(f"`{name}`" for name in entries[:8]) or "empty"
            more = f" (+{len(entries) - 8} more)" if len(entries) > 8 else ""
            lines.append(
                f"- {label} (`{cdir.resolve()}`): {len(entries)} item(s) ({preview}{more})"
            )
        if lit_stubs:
            stub_preview = ", ".join(f"`{p.name}`" for p in lit_stubs[:6])
            lines.append(
                f"- Abstract/landing HTML stubs in `{lit_dir.resolve()}` (not full text; replace "
                f"with full PDF/HTML/source before citing): {stub_preview}"
            )

        wf_name, session_ext_refs = resolve_session_workflow_and_external_refs(session_dir)
        no_benchmarks = read_no_external_benchmarks_confirmed(session_dir)

        pool, items, pool_load_error = _load_pool_readonly(session_dir)
        if items:
            total_cand, ext_grounded, closed_streak = summarize_research_grounding(
                items,
                session_external_refs=session_ext_refs,
                no_external_benchmarks=no_benchmarks,
                workflow_name=wf_name,
                authorized_roots=read_authorized_public_ref_roots(session_dir),
            )
            landmarks = read_reference_landmarks(session_dir)
            stagnant_streak = compute_settled_since_primary_advance(
                items,
                landmarks=landmarks,
                workflow_name=wf_name,
            )
            active_items = [it for it in items if it.status in ACTIVE_EXPLORATION_STATUSES]
            lines.extend(
                [
                    "",
                    "### Blind-Spot & External Research Coverage Snapshot",
                    f"- External grounding across `{total_cand}` non-baseline candidate(s): "
                    f"`{ext_grounded}` externally grounded, "
                    f"trailing closed-door zero-external-ref streak `{closed_streak}`, "
                    f"settled-since-primary-advance streak `{stagnant_streak}`"
                    + (" (`no_external_benchmarks=True` confirmed)." if no_benchmarks else "."),
                ]
            )
            if session_ext_refs:
                lines.append(
                    "- Session-level external primary references: "
                    + ", ".join(f"`{ref}`" for ref in session_ext_refs[:8])
                )
            if active_items:
                active_bits = [
                    f"`#{it.exploration_id}` `{it.name}` (`{it.status}`"
                    + (f", family=`{it.mechanism_family}`" if it.mechanism_family else "")
                    + f", external_refs={len(it.external_refs)})"
                    for it in active_items[:8]
                ]
                lines.append("- Active in-flight branches: " + "; ".join(active_bits))

        transcript_heading = (
            "### Recent Active Transcripts & Oversight Logs"
            if mode_label == "live"
            else "### All-Role `0..N` Full-Lifecycle Transcripts & Oversight Logs"
        )
        lines.extend(["", transcript_heading])
        transcript_rows = _collect_all_role_transcripts(session_dir, mode_label=mode_label)
        if transcript_rows:
            lines.extend(transcript_rows)
        else:
            lines.append("- No saved member JSONL transcripts recorded on disk.")

        watchdog_files = WatchdogReports(session_dir).list()
        if watchdog_files:
            shown_wd = ", ".join(f"`{p.resolve()}`" for p in watchdog_files[-6:])
            lines.append(
                f"- Published `Watchdog` reviews ({len(watchdog_files)} total, latest): {shown_wd}"
            )

        lines.extend(["", "### `0..N` Exploration Nodes, Raw `artifacts/`, and Counter-Evidence"])
        if pool_load_error is not None:
            one_line_error = " ".join(pool_load_error.split())
            lines.append(
                f"- Failed to load `ExplorationPool` from `explorations/lineage.sqlite3`: {one_line_error}"
            )
            continue
        if pool is None or not items:
            lines.append("- No `ExplorationPool` items recorded in `explorations/lineage.sqlite3`.")
            continue

        eligible_items = [
            it
            for it in items
            if (eid := (it.exploration_id or "?")) == BASELINE_ID
            or it.status in ("mature", "retired")
            or eid in focus_set
        ]
        earlier_items: list[ExplorationItem] = []
        for item in eligible_items:
            eid = item.exploration_id or "?"
            is_focus = eid in focus_set
            keep_full_in_live = (
                is_focus
                or (eid == BASELINE_ID and not processed_set)
                or (eid != BASELINE_ID and item.status == "mature" and eid not in processed_set)
            )
            if mode_label == "live" and not keep_full_in_live:
                has_unprocessed_card_cue = False
                if eid != BASELINE_ID and eid not in processed_set:
                    item_dir = pool.item_directory(eid, item.name)
                    rec_path = item_dir / item.exploration_record_path
                    has_unprocessed_card_cue = any(
                        is_disproved for _, is_disproved in resolve_item_knowledge_refs(item)
                    ) or (rec_path.is_file() and bool(_extract_counterevidence_mentions(rec_path)))
                if not has_unprocessed_card_cue:
                    earlier_items.append(item)
                    continue
            lines.extend(_format_node_dossier_block(pool, item, is_focus=is_focus))

        if earlier_items:
            recent_mature_ids = {
                (it.exploration_id or "?")
                for it in [
                    x
                    for x in earlier_items
                    if x.status == "mature" and (x.exploration_id or "?") != BASELINE_ID
                ][-_LIVE_RECENT_MATURE_INDEX_LIMIT:]
            }
            recent_other_ids = {
                (it.exploration_id or "?")
                for it in [
                    x
                    for x in earlier_items
                    if x.status != "mature" and (x.exploration_id or "?") != BASELINE_ID
                ][-_LIVE_RECENT_OTHER_INDEX_LIMIT:]
            }
            window_ids = {BASELINE_ID, *recent_mature_ids, *recent_other_ids}
            omitted_items: list[ExplorationItem] = []
            compact_historical_rows: list[str] = []
            for item in earlier_items:
                eid = item.exploration_id or "?"
                if eid not in window_ids:
                    omitted_items.append(item)
                    continue
                item_dir = pool.item_directory(eid, item.name)
                rec_path = item_dir / item.exploration_record_path
                parents = ", ".join(f"`#{p}`" for p in item.parent_exploration_ids) or "none"
                summary_txt = " ".join(
                    (
                        item.branch_stop_reason
                        or "; ".join(item.reusable_contributions[:2])
                        or "settled earlier"
                    ).split()
                )[:160]
                reusable_clause = ""
                if item.reusable_contributions and item.branch_stop_reason:
                    reusable_txt = " ".join(
                        "; ".join(item.reusable_contributions[:2]).split()
                    )[:120]
                    reusable_clause = f"; reusable: {reusable_txt}"
                rec_clause = f", record `{rec_path.resolve()}`" if rec_path.is_file() else ""
                compact_historical_rows.append(
                    f"- Earlier `{item.status}` `#{eid}` (`{item.name}`, parents: {parents}): "
                    f"{summary_txt}{reusable_clause}{rec_clause}"
                )
            if omitted_items:
                db_path = (
                    session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
                ).resolve()
                exp_root = (session_dir / EXPLORATIONS_DIR_NAME).resolve()
                omitted_mature = sum(1 for it in omitted_items if it.status == "mature")
                omitted_retired = len(omitted_items) - omitted_mature
                first_id = omitted_items[0].exploration_id or "?"
                last_id = omitted_items[-1].exploration_id or "?"
                compact_historical_rows.insert(
                    0,
                    f"- `{len(omitted_items)}` older already-curated node(s) "
                    f"(`#{first_id}`..`#{last_id}`; `{omitted_mature}` mature, "
                    f"`{omitted_retired}` retired) omitted from this incremental live dossier; "
                    f"query `{db_path}` (`explorations/lineage.sqlite3`) or inspect "
                    f"`{exp_root}` on demand.",
                )
            heading = (
                "#### Earlier Already-Curated Historical Nodes (Recent Window & Archival Pointer)"
                if omitted_items
                else "#### Earlier Already-Curated Historical Nodes (Recent Window)"
            )
            lines.extend([heading, *compact_historical_rows])

    output_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(output_path, "\n".join(lines).rstrip() + "\n")
    dedup_roots = tuple(dict.fromkeys(evidence_roots))
    return output_path.resolve(), dedup_roots


def _collect_all_role_transcripts(
    session_dir: Path,
    *,
    mode_label: str = "live",
) -> list[str]:
    """Enumerate saved transcripts across primary session workgroups and attached sidecars.

    In `live` mode, bounds each `(scope, workgroup)` to the most recently modified members and
    omits duplicate start-path spans so long sessions with many rotated seats stay compact while
    linking directly to the owning transcript directory for on-demand historical inspection.
    """
    roots: list[tuple[str, Path]] = [("session", session_dir)]
    sub_root = session_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    for sidecar_name in ("sidecar-checker", "sidecar-watchdog"):
        cand = sub_root / sidecar_name
        if cand.is_dir():
            roots.append((sidecar_name, cand))

    rows: list[str] = []
    for scope_label, root_dir in roots:
        prefix = "" if scope_label == "session" else f"[{scope_label}] "
        members = sorted(
            discover_saved_members(root_dir),
            key=lambda pair: (int(workgroup_order(pair[0])), pair[0], pair[1]),
        )
        by_workgroup: dict[str, list[tuple[str, list[Path], int, float]]] = {}
        for wg_name, ag_name in members:
            files = list_saved_member_transcript_files(root_dir, wg_name, ag_name)
            if not files:
                continue
            total_kb = sum(_file_size_bytes(f) for f in files) / 1024.0
            latest_mtime = max(_file_mtime_ns(f) for f in files)
            by_workgroup.setdefault(wg_name, []).append((ag_name, files, latest_mtime, total_kb))

        for wg_name, entries in by_workgroup.items():
            omitted_count = 0
            selected = entries
            if mode_label == "live" and len(entries) > _LIVE_TRANSCRIPT_MEMBERS_PER_WORKGROUP:
                recent_names = {
                    ag_name
                    for ag_name, _, _, _ in sorted(
                        entries,
                        key=lambda item: (item[2], item[0]),
                        reverse=True,
                    )[:_LIVE_TRANSCRIPT_MEMBERS_PER_WORKGROUP]
                }
                selected = [entry for entry in entries if entry[0] in recent_names]
                omitted_count = len(entries) - len(selected)

            for ag_name, files, _, total_kb in selected:
                latest = files[-1].resolve()
                if mode_label == "live":
                    span = (
                        f"`{latest}` ({len(files)} transcript file(s), {total_kb:.1f} KB)"
                        if len(files) > 1
                        else f"`{latest}` (1 transcript file, {total_kb:.1f} KB)"
                    )
                    rows.append(f"- {prefix}`{wg_name}/{ag_name}`: {span}")
                else:
                    first = files[0].resolve()
                    span = (
                        f"`{first}` .. `{latest}` ({len(files)} transcript file(s), {total_kb:.1f} KB)"
                        if len(files) > 1
                        else f"`{latest}` (1 transcript file, {total_kb:.1f} KB)"
                    )
                    rows.append(f"- {prefix}`{wg_name}/{ag_name}` (`0..N` trajectory): {span}")

            if omitted_count > 0 and selected:
                harnesses_root = (
                    root_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
                ).resolve()
                archive_dir = harnesses_root
                try:
                    common_dir = Path(
                        os.path.commonpath(
                            [files[-1].resolve().parent for _, files, _, _ in entries]
                        )
                    )
                    if common_dir.is_relative_to(harnesses_root):
                        archive_dir = common_dir
                except ValueError:
                    archive_dir = harnesses_root
                rows.append(
                    f"- {prefix}`{wg_name}`: `{omitted_count}` earlier rotated/archived member "
                    f"transcript(s) omitted; inspect `{archive_dir}` on demand."
                )
    return rows


def _load_pool_readonly(
    session_dir: Path,
) -> tuple[ExplorationPool | None, list[ExplorationItem], str | None]:
    """Open `ExplorationPool` read-only when `explorations/lineage.sqlite3` exists, surfacing errors."""
    db_file = session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if not db_file.is_file():
        return None, [], None
    try:
        pool = ExplorationPool(session_dir, read_only=True)
        return pool, pool.list(), None
    except (OSError, sqlite3.Error, ValueError) as error:
        logger.warning(
            "Failed to open read-only ExplorationPool at {}: {}",
            db_file,
            error,
        )
        return None, [], str(error)


def _format_node_dossier_block(
    pool: ExplorationPool,
    item: ExplorationItem,
    *,
    is_focus: bool,
) -> list[str]:
    """Render primary on-disk coordinates, measurements, and counter-evidence cues for one node."""
    eid = item.exploration_id or "?"
    item_dir = pool.item_directory(eid, item.name)
    focus_badge = " [NEWLY SETTLED BATCH TARGET]" if is_focus else ""
    parents = ", ".join(f"`#{p}`" for p in item.parent_exploration_ids) or "none"
    out = [
        f"#### Node `#{eid}`: `{item.name}` (`{item.status}`, parents: {parents}){focus_badge}",
    ]
    if item.measurements:
        m_bits = [
            f"`{m.condition}/{m.metric}`={m.value}{f' {m.unit}' if m.unit else ''} ({m.status})"
            for m in item.measurements[:6]
            if m.value is not None
        ]
        if m_bits:
            out.append("- Recorded measurements: " + "; ".join(m_bits))
    if item.reusable_contributions:
        out.append(
            "- Verified reusable contributions: " + "; ".join(item.reusable_contributions[:4])
        )
    if item.branch_stop_reason:
        out.append(
            f"- Settlement / retirement reason: {' '.join(item.branch_stop_reason.split())[:240]}"
        )
    if item.external_refs:
        out.append(
            "- Cited external references: "
            + ", ".join(f"`{ref}`" for ref in item.external_refs[:6])
        )
    resolved_kb_refs = resolve_item_knowledge_refs(item)
    if resolved_kb_refs:
        out.append(
            "- Cited knowledge cards: "
            + ", ".join(
                format_knowledge_ref_label(path, is_disproved)
                for path, is_disproved in resolved_kb_refs[:6]
            )
        )

    if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
        out.append(f"- Workspace checkout: `{Path(item.code_workspace_path).resolve()}`")
    patch_path = item_dir / WORKSPACE_PATCH_FILENAME
    if patch_path.is_file():
        out.append(f"- Workspace diff patch: `{patch_path.resolve()}`")
    exp_json = item_dir / EXPERIMENT_REPORT_FILENAME
    if exp_json.is_file():
        out.append(f"- Experiment report JSON: `{exp_json.resolve()}`")
    artifacts_dir = item_dir / "artifacts"
    if artifacts_dir.is_dir():
        resolved_art = artifacts_dir.resolve()
        prefix = f"`{resolved_art}/"
        rel_entries = [
            f"`{entry[len(prefix) :]}" if entry.startswith(prefix) else entry
            for entry in summarize_artifacts_inventory(artifacts_dir)
        ]
        if rel_entries:
            out.append(f"- Raw `artifacts/` (`{resolved_art}`): " + ", ".join(rel_entries))
    rec_path = item_dir / item.exploration_record_path
    if rec_path.is_file():
        out.append(
            f"- Author `record.md` (untrusted narrative to cross-check): `{rec_path.resolve()}`"
        )
        counter_lines = _extract_counterevidence_mentions(rec_path)
        if counter_lines:
            out.append(
                "- Counter-evidence / prior-card revision cues in `record.md`: "
                + " | ".join(counter_lines)
            )
    return out


def _extract_counterevidence_mentions(record_path: Path) -> list[str]:
    """Surface up to 3 lines in `record.md` flagging disproved or narrowed prior knowledge cards."""
    matches: list[str] = []
    with suppress(OSError, UnicodeError):
        for raw_line in record_path.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = " ".join(raw_line.strip().split())
            if (
                cleaned
                and not cleaned.startswith("#")
                and _KNOWLEDGE_CARD_MENTION_RE.search(cleaned)
            ):
                matches.append(cleaned[:180])
                if len(matches) >= 3:
                    break
    return matches


def _file_size_bytes(path: Path) -> int:
    with suppress(OSError):
        return path.stat().st_size
    return 0


def _file_mtime_ns(path: Path) -> int:
    with suppress(OSError):
        return path.stat().st_mtime_ns
    return 0
