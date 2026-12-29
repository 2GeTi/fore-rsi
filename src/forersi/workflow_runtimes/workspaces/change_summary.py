# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Exploration-pool diff caching, cumulative `#0` lineage manifests, Checker coordinates, and Screen-1 footprints.

Layered strictly above `workspaces.diff_format` (pure parsing/formatting) and
`workspaces.diff_collector` (physical Git/filesystem diffing), adding pool-aware state:
  - bounded thread-safe LRU memoization for settled `mature`/`retired` node diffs
  - `#0 -> candidate` cumulative deltas across active and reclaimed checkouts
  - blind `Checker` candidate diff coordinates (`Lstart-Lend` spans + parent paths)
  - Screen-1 lead footprint, touched-subsystem density/call-chain, frontier delta, and active slot deltas
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast

from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    collect_workspace_code_footprint,
    infer_primary_mature_leader_id,
)
from forersi.workflow_runtimes.knowledge.shared_docs import SHARED_DIR_NAME
from forersi.workflow_runtimes.types import BASELINE_ID
from forersi.workflow_runtimes.workspaces.diff_collector import (
    collect_git_unified_diff_spans,
    collect_subsystem_caller_graph,
    collect_workspace_diff,
    collect_workspace_file_deltas,
    collect_workspace_numstat_lines,
    git_commit_contains_path,
)
from forersi.workflow_runtimes.workspaces.diff_format import (
    WORKSPACE_PATCH_FILENAME,
    UnifiedDiffFileInfo,
    diff_two_files_line_spans,
    format_largest_modified_module,
    parse_unified_diff_line_spans,
    read_file_text_line_count,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
    from forersi.workflow_runtimes.monitoring.activity_pulse import MemberInFlightPulse

_UNSET_PARENT = object()
_SETTLED_CACHE_MAXSIZE = 512
_SETTLED_CACHE_LOCK = threading.Lock()
_SETTLED_DIFF_CACHE: OrderedDict[tuple[object, ...], object] = OrderedDict()
_MAX_COORDINATE_FILES = 24

__all__ = [
    "build_screen1_footprint_lines",
    "collect_candidate_diff_coordinates",
    "collect_item_numstat_lines",
    "collect_item_workspace_deltas",
    "resolve_cumulative_baseline_deltas",
    "resolve_parent_exploration_item",
]


# ------------------------------------------------------------------
# Settled-node diff LRU cache and `#0 -> candidate` lineage manifests
# ------------------------------------------------------------------


def _immutable_item_fp(item: ExplorationItem | None) -> str | None:
    """Return a stable content fingerprint strictly for settled `mature` or `retired` nodes."""
    if item is None or item.status not in ("mature", "retired"):
        return None
    fp = (item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint or "").strip()
    return fp or None


def resolve_parent_exploration_item(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
) -> ExplorationItem | None:
    """Resolve `item`'s physical provisioned or primary parent item from `items_by_id`."""
    if (item.exploration_id or "").strip() == BASELINE_ID:
        return None
    pid = item.provisioned_from_parent_id or (
        item.parent_exploration_ids[0] if item.parent_exploration_ids else None
    )
    return items_by_id.get(pid) if pid else items_by_id.get(BASELINE_ID)


def _cached_settled_item_diff[ValT](
    pool: ExplorationPool | None,
    items_by_id: Mapping[str, ExplorationItem],
    item: ExplorationItem,
    tag_key: str,
    fn: Callable[[Path | None, Path | None, str | None, str, Path | None], ValT],
    *,
    parent: object = _UNSET_PARENT,
    use_patch: bool = True,
    workspace_override: Path | None = None,
) -> ValT:
    """Resolve `item` vs parent paths/fingerprints and memoize settled-node diffs in O(1)."""
    ws_p = workspace_override or (
        Path(item.code_workspace_path) if item.code_workspace_path else None
    )
    p_it = (
        resolve_parent_exploration_item(item, items_by_id)
        if parent is _UNSET_PARENT
        else cast("ExplorationItem | None", parent)
    )
    b_ws = Path(p_it.code_workspace_path) if p_it and p_it.code_workspace_path else None
    b_fp = (
        (p_it.verified_workspace_fingerprint or p_it.submitted_workspace_fingerprint or None)
        if p_it
        else None
    )
    b_lbl = f"#{p_it.exploration_id}" if p_it and p_it.exploration_id else "HEAD"
    pf: Path | None = None
    if use_patch and pool is not None and item.exploration_id:
        cand = pool.item_file(item.exploration_id, WORKSPACE_PATCH_FILENAME, name=item.name)
        if cand.is_file():
            pf = cand
    n_fp, p_fp, ws_ok = (
        _immutable_item_fp(item),
        _immutable_item_fp(p_it),
        bool(ws_p and ws_p.is_dir()),
    )
    key: tuple[object, ...] | None = None
    if workspace_override is None and n_fp and (p_it is None or p_fp) and (ws_ok or pf is not None):
        pm = pf.stat().st_mtime_ns if (not ws_ok and pf is not None and pf.exists()) else 0
        key = (
            tag_key,
            f"{ws_p}|{ws_ok}|{n_fp}",
            f"{b_ws}|{bool(b_ws and b_ws.is_dir())}|{p_fp or b_fp}",
            f"{pf}|{pm}",
        )
        with _SETTLED_CACHE_LOCK:
            if (hit := _SETTLED_DIFF_CACHE.get(key)) is not None:
                _SETTLED_DIFF_CACHE.move_to_end(key)
                return cast(ValT, hit)
    val = fn(ws_p, b_ws, b_fp, b_lbl, pf)
    if key is not None:
        with _SETTLED_CACHE_LOCK:
            _SETTLED_DIFF_CACHE[key] = val
            _SETTLED_DIFF_CACHE.move_to_end(key)
            while len(_SETTLED_DIFF_CACHE) > _SETTLED_CACHE_MAXSIZE:
                _SETTLED_DIFF_CACHE.popitem(last=False)
    return val


def collect_item_workspace_deltas(
    pool: ExplorationPool | None,
    items_by_id: Mapping[str, ExplorationItem],
    item: ExplorationItem,
    *,
    parent: object = _UNSET_PARENT,
    use_patch: bool = True,
    workspace_override: Path | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Compute `(relative_path, added_lines, deleted_lines)` for `item` with settled-node memoization."""
    return _cached_settled_item_diff(
        pool,
        items_by_id,
        item,
        "deltas",
        lambda ws, bws, bfp, _, pf: collect_workspace_file_deltas(
            ws, baseline_workspace_path=bws, baseline_fingerprint=bfp, archived_patch_path=pf
        ),
        parent=parent,
        use_patch=use_patch,
        workspace_override=workspace_override,
    )


def collect_item_numstat_lines(
    pool: ExplorationPool | None,
    items_by_id: Mapping[str, ExplorationItem],
    item: ExplorationItem,
    *,
    parent: object = _UNSET_PARENT,
    baseline_label: str = "",
    use_patch: bool = True,
    workspace_override: Path | None = None,
    include_unchanged_inventory: bool = True,
) -> tuple[str, ...]:
    """Render memoized per-file `+added/-deleted` numstat lines for `item`."""
    return _cached_settled_item_diff(
        pool,
        items_by_id,
        item,
        f"ns:{baseline_label}:{int(include_unchanged_inventory)}",
        lambda ws, bws, bfp, tag, pf: (
            tuple(
                collect_workspace_numstat_lines(
                    ws,
                    baseline_workspace_path=bws,
                    baseline_fingerprint=bfp,
                    archived_patch_path=pf,
                    baseline_label=baseline_label or tag,
                    include_unchanged_inventory=include_unchanged_inventory,
                )
            )
            if ws
            else ()
        ),
        parent=parent,
        use_patch=use_patch,
        workspace_override=workspace_override,
    )


def resolve_cumulative_baseline_deltas(
    pool: ExplorationPool | None,
    items_by_id: Mapping[str, ExplorationItem],
    item: ExplorationItem,
    *,
    workspace_override: Path | None = None,
) -> tuple[str, tuple[tuple[str, int, int], ...]]:
    """Compute `#0 -> item` cumulative `(rel_path, added, deleted)` deltas even across reclaimed checkouts."""
    root_base = items_by_id.get(BASELINE_ID)
    if root_base is not None:
        direct = collect_item_workspace_deltas(
            pool,
            items_by_id,
            item,
            parent=root_base,
            use_patch=False,
            workspace_override=workspace_override,
        )
        if direct:
            return "exact vs `#0`", direct

    merged: OrderedDict[str, tuple[int, int]] = OrderedDict()
    chain: list[ExplorationItem] = []
    cur: ExplorationItem | None = item
    seen: set[str] = set()
    while (
        cur is not None
        and cur.exploration_id
        and cur.exploration_id != BASELINE_ID
        and cur.exploration_id not in seen
    ):
        seen.add(cur.exploration_id)
        chain.append(cur)
        cur = resolve_parent_exploration_item(cur, items_by_id)
    for node in reversed(chain):
        ovr = workspace_override if node.exploration_id == item.exploration_id else None
        for rel, add, rem in collect_item_workspace_deltas(
            pool, items_by_id, node, use_patch=True, workspace_override=ovr
        ):
            pa, pr = merged.get(rel, (0, 0))
            merged[rel] = (pa + add, pr + rem)
    label = "exact vs `#0`" if len(chain) <= 1 else "accumulated across `#0` lineage steps"
    return label, tuple((rel, a, r) for rel, (a, r) in merged.items())


# ------------------------------------------------------------------
# Blind `Checker` candidate diff coordinates (`Lstart-Lend` spans)
# ------------------------------------------------------------------


def _build_diff_coordinates_against_anchor(
    checkout: Path,
    *,
    base_ws: Path | None,
    base_fp: str | None,
    base_label: str,
    patch_arg: Path | None = None,
    fallback_deltas_fn: Callable[[], tuple[str, tuple[tuple[str, int, int], ...]]] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Format `(changed_files_summary, changed_file_coordinates)` comparing `checkout` to `base_label`."""
    checkout_exists = checkout.is_dir()
    diff_collection = collect_workspace_diff(
        checkout if checkout_exists else None,
        baseline_workspace_path=base_ws,
        baseline_fingerprint=base_fp,
        archived_patch_path=patch_arg,
        baseline_label=base_label,
    )
    deltas = diff_collection.flat_deltas()
    used_fallback = False
    fallback_label_note = ""
    if not deltas and fallback_deltas_fn is not None:
        fallback_label_note, fallback_deltas = fallback_deltas_fn()
        if fallback_deltas:
            deltas = fallback_deltas
            used_fallback = True
    if not deltas:
        summary = (
            f"0 modified or new files in `{checkout}` vs {base_label}"
            if checkout_exists
            else f"checkout `{checkout}` unavailable on disk"
        )
        return summary, ()

    total_added = sum(add for _, add, _ in deltas)
    total_deleted = sum(rem for _, _, rem in deltas)
    clean_commit = (
        diff_collection.clean_git_ref
        if (
            checkout_exists
            and not used_fallback
            and diff_collection.source == "git_ref"
            and diff_collection.clean_git_ref is not None
            and diff_collection.clean_git_ref != "HEAD"
        )
        else None
    )
    untracked_paths = (
        {rel for rel, _, _ in diff_collection.created_or_untracked}
        if (diff_collection.source == "git_ref" and not used_fallback)
        else set()
    )
    git_info_by_rel: dict[str, UnifiedDiffFileInfo] = (
        collect_git_unified_diff_spans(checkout, diff_ref=clean_commit)
        if clean_commit is not None
        else {}
    )
    patch_info_by_rel: dict[str, UnifiedDiffFileInfo] = {}
    if not git_info_by_rel and base_ws is None and patch_arg is not None and not used_fallback:
        with suppress(OSError):
            patch_info_by_rel = parse_unified_diff_line_spans(
                patch_arg.read_text(encoding="utf-8", errors="replace")
            )

    ordered_deltas = sorted(deltas, key=lambda row: (-(row[1] + row[2]), row[0]))
    coord_rows: list[str] = []
    for rel_posix, added, deleted in ordered_deltas[:_MAX_COORDINATE_FILES]:
        cand_file = (checkout / rel_posix).resolve() if checkout_exists else Path(rel_posix)
        cand_exists = checkout_exists and cand_file.is_file()
        cur_lines = read_file_text_line_count(cand_file) if cand_exists else 0
        git_info = git_info_by_rel.get(rel_posix)
        if base_ws is not None and not used_fallback:
            base_file = base_ws / rel_posix
            parent_lines = read_file_text_line_count(base_file) if base_file.is_file() else 0
        elif checkout_exists and clean_commit is not None:
            if rel_posix in untracked_paths:
                existed_in_parent = False
            elif git_info is not None:
                existed_in_parent = not git_info.is_new_file
            else:
                existed_in_parent = git_commit_contains_path(checkout, clean_commit, rel_posix)
            parent_lines = (
                max(0, cur_lines - added + deleted)
                if (existed_in_parent and cand_exists)
                else (deleted if existed_in_parent else 0)
            )
        else:
            parent_lines = max(0, cur_lines - added + deleted) if cand_exists else deleted

        spans: tuple[str, ...] = git_info.spans if git_info is not None else ()
        if (
            not spans
            and base_ws is not None
            and not used_fallback
            and cand_exists
            and (base_ws / rel_posix).is_file()
        ):
            spans = diff_two_files_line_spans(base_ws / rel_posix, cand_file)
        if not spans and (patch_info := patch_info_by_rel.get(rel_posix)) is not None:
            spans = patch_info.spans

        span_txt = f"; changed spans: {', '.join(spans)}" if spans else ""
        if not cand_exists and deleted > 0:
            coord_rows.append(
                f"`{rel_posix}` (deleted vs {base_label}: `{parent_lines} -> 0` lines, `-{deleted}`)"
            )
        elif parent_lines == 0 and added > 0 and deleted == 0:
            coord_rows.append(f"`{cand_file}` (new file: `0 -> {cur_lines}` lines, `+{added}`)")
        else:
            coord_rows.append(
                f"`{cand_file}` (`{parent_lines} -> {cur_lines}` lines, `+{added}/-{deleted}`{span_txt})"
            )
    if len(ordered_deltas) > _MAX_COORDINATE_FILES:
        coord_rows.append(
            f"... +{len(ordered_deltas) - _MAX_COORDINATE_FILES} additional changed file(s) under `{checkout}`"
        )
    label_clause = (
        fallback_label_note if (used_fallback and fallback_label_note) else f"vs {base_label}"
    )
    summary = (
        f"{len(deltas)} file(s) changed {label_clause} (`+{total_added}/-{total_deleted}` lines)"
    )
    return summary, tuple(coord_rows)


def collect_candidate_diff_coordinates(
    pool: ExplorationPool,
    item: ExplorationItem,
    checkout: Path,
) -> dict[str, object]:
    """Compute parent workspace paths, primary-parent `Lstart-Lend` coordinates, and `#0 -> candidate` coordinates."""
    eid = item.exploration_id or ""
    parent_ids = list(dict.fromkeys(item.parent_exploration_ids))
    anchor_ids = list(parent_ids)
    if eid != BASELINE_ID and BASELINE_ID not in anchor_ids:
        anchor_ids.append(BASELINE_ID)

    parent_coordinates: list[str] = []
    resolved_anchors: dict[str, tuple[ExplorationItem, Path | None, Path | None]] = {}
    for pid in anchor_ids:
        with suppress(FileNotFoundError):
            p_item = pool.get(pid)
            p_dir = pool.item_directory(pid, p_item.name)
            p_ws = (
                Path(p_item.code_workspace_path).resolve()
                if p_item.code_workspace_path and Path(p_item.code_workspace_path).is_dir()
                else None
            )
            p_patch = p_dir / WORKSPACE_PATCH_FILENAME
            p_patch_resolved = p_patch.resolve() if p_patch.is_file() else None
            resolved_anchors[pid] = (p_item, p_ws, p_patch_resolved)
            role_tag = (
                "baseline `#0`"
                if pid == BASELINE_ID and pid not in parent_ids
                else f"parent `#{pid}`"
            )
            if p_ws is not None:
                parent_coordinates.append(f"{role_tag} (`{p_item.name}`): `{p_ws}`")
            elif p_patch_resolved is not None:
                parent_coordinates.append(
                    f"{role_tag} (`{p_item.name}`): reclaimed checkout (archived patch `{p_patch_resolved}`)"
                )

    base_id = (
        item.provisioned_from_parent_id
        if item.provisioned_from_parent_id in resolved_anchors
        else (
            parent_ids[0]
            if parent_ids and parent_ids[0] in resolved_anchors
            else (BASELINE_ID if eid != BASELINE_ID and BASELINE_ID in resolved_anchors else None)
        )
    )
    base_ws: Path | None = None
    base_fp: str | None = None
    if base_id is not None:
        b_item, base_ws, _ = resolved_anchors[base_id]
        base_fp = b_item.verified_workspace_fingerprint or b_item.submitted_workspace_fingerprint

    item_dir = pool.item_directory(eid, item.name) if eid else checkout
    archived_patch = item_dir / WORKSPACE_PATCH_FILENAME
    patch_arg = archived_patch if archived_patch.is_file() else None
    base_label = f"`#{base_id}`" if base_id is not None else "`HEAD`"
    primary_summary, primary_coords = _build_diff_coordinates_against_anchor(
        checkout,
        base_ws=base_ws,
        base_fp=base_fp,
        base_label=base_label,
        patch_arg=patch_arg,
    )

    baseline_summary = ""
    baseline_coords: tuple[str, ...] = ()
    if (
        eid != BASELINE_ID
        and BASELINE_ID in resolved_anchors
        and (base_id != BASELINE_ID or len(parent_ids) > 1)
    ):
        root_item, root_ws, _ = resolved_anchors[BASELINE_ID]
        root_fp = (
            root_item.verified_workspace_fingerprint or root_item.submitted_workspace_fingerprint
        )

        def _lazy_cumulative_fallback() -> tuple[str, tuple[tuple[str, int, int], ...]]:
            items_by_id = {it.exploration_id: it for it in pool.list() if it.exploration_id}
            return resolve_cumulative_baseline_deltas(
                pool,
                items_by_id,
                item,
                workspace_override=checkout if checkout.is_dir() else None,
            )

        baseline_summary, baseline_coords = _build_diff_coordinates_against_anchor(
            checkout,
            base_ws=root_ws,
            base_fp=root_fp,
            base_label="`#0`",
            patch_arg=None,
            fallback_deltas_fn=_lazy_cumulative_fallback,
        )

    return {
        "parent_coordinates": tuple(parent_coordinates),
        "changed_files_summary": primary_summary,
        "changed_file_coordinates": primary_coords,
        "baseline_changed_files_summary": baseline_summary,
        "baseline_changed_file_coordinates": baseline_coords,
    }


# ------------------------------------------------------------------
# Screen-1 lead footprint, frontier delta, and active slot deltas
# ------------------------------------------------------------------


def _coerce_int(raw: object) -> int:
    """Coerce numeric or signed-digit string footprint values to `int`, defaulting to `0`."""
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int | float):
        return int(raw)
    return int(raw.strip()) if isinstance(raw, str) and raw.strip().lstrip("-").isdigit() else 0


def _format_slot_delta_entry(
    hdr: str,
    add_n: int,
    rem_n: int,
    fn: int,
    untr: int,
    top_c: str = "",
) -> str:
    """Format one active slot's `Base -> Current` code delta clause."""
    net = add_n - rem_n
    pos = "net_subtraction" if net < 0 else ("net_addition" if net > 0 else "net_zero")
    return f"{hdr}: +{add_n}/-{rem_n} lines (net {net:+d}L, `{pos}`, {fn} file(s), +{untr} untracked{top_c})"


def build_screen1_footprint_lines(
    session_dir: Path,
    pool: ExplorationPool | None,
    items: Sequence[ExplorationItem],
    items_by_id: Mapping[str, ExplorationItem],
    mature_candidates: Sequence[ExplorationItem],
    *,
    candidate_ids: Sequence[str] = (),
    pulses: Sequence[MemberInFlightPulse] = (),
    review_tree_delta: Mapping[str, object] | None = None,
    incremental_watchdog_turn: bool = False,
    verification_workspaces: Mapping[str, Path] | None = None,
) -> list[str]:
    """Render Screen-1 lead footprint, sibling density, symbol callers, frontier delta, and slot deltas."""
    out: list[str] = []
    line_memo: dict[str, tuple[int, int | None]] = {}

    def item_totals(
        target: ExplorationItem | None, ws_override: Path | None = None
    ) -> tuple[int, int | None]:
        ws = ws_override or (
            Path(target.code_workspace_path) if target and target.code_workspace_path else None
        )
        if target is None or ws is None or not ws.is_dir():
            return 0, None
        mkey = f"{target.exploration_id}:{ws}"
        if mkey not in line_memo:
            fp = collect_workspace_code_footprint(
                ws,
                workspace_fingerprint=_immutable_item_fp(target) if ws_override is None else None,
            )
            fn = _coerce_int(fp["source_files"])
            line_memo[mkey] = (fn, _coerce_int(fp["total_lines"]) if fn > 0 else None)
        return line_memo[mkey]

    base_item = items_by_id.get(BASELINE_ID)
    base_files, base_lines = item_totals(base_item)
    lead_item: ExplorationItem | None = None
    lead_ws_ovr: Path | None = None
    for raw_cid in candidate_ids:
        cid = str(raw_cid).strip()
        cand_t = items_by_id.get(cid)
        cand_ws = (verification_workspaces or {}).get(cid) or (
            Path(cand_t.code_workspace_path) if cand_t and cand_t.code_workspace_path else None
        )
        if cand_t is not None and cand_ws is not None and cand_ws.is_dir():
            lead_item, lead_ws_ovr = cand_t, (verification_workspaces or {}).get(cid)
            break
    if lead_item is None:
        lead_item = next(
            (
                c
                for c in reversed(items)
                if c.exploration_id != BASELINE_ID
                and c.status in ("mature", "exploring", "queued_for_experiment", "experimenting")
                and c.code_workspace_path
                and Path(c.code_workspace_path).is_dir()
            ),
            base_item,
        )

    shared_dir = session_dir / SHARED_DIR_NAME
    lead_ws = lead_ws_ovr or (
        Path(lead_item.code_workspace_path) if lead_item and lead_item.code_workspace_path else None
    )
    if lead_item is not None and lead_ws is not None and lead_ws.is_dir():
        lead_parent = resolve_parent_exploration_item(lead_item, items_by_id)
        _, p_lines = item_totals(lead_parent)
        lead_deltas = (
            collect_item_workspace_deltas(
                pool, items_by_id, lead_item, use_patch=False, workspace_override=lead_ws_ovr
            )
            if lead_item.exploration_id != BASELINE_ID
            else ()
        )
        touched_rels = tuple(rel for rel, _, _ in lead_deltas)
        fp = collect_workspace_code_footprint(
            lead_ws,
            shared_directory=shared_dir,
            baseline_total_lines=base_lines,
            parent_total_lines=p_lines,
            touched_relative_paths=touched_rels,
            workspace_fingerprint=_immutable_item_fp(lead_item) if lead_ws_ovr is None else None,
        )
        raw_top, sh_top = fp["top_largest_files"], fp.get("shared_top_files")
        top_txt = (
            ", ".join(f"`{n}` ({c}L)" for n, c in raw_top)
            if isinstance(raw_top, list) and raw_top
            else "none"
        )
        sh_txt = (
            f"; top in `shared/`: {', '.join(f'`{n}` ({c}L)' for n, c in sh_top)}"
            if isinstance(sh_top, list) and sh_top
            else ""
        )
        d_clauses: list[str] = []
        if lead_deltas:
            add_n, rem_n = sum(a for _, a, _ in lead_deltas), sum(r for _, _, r in lead_deltas)
            d_clauses.append(f"Base -> Current +{add_n}/-{rem_n} lines (net {add_n - rem_n:+d}L)")
        if (
            isinstance(pd := fp.get("delta_vs_parent_lines"), int)
            and lead_parent
            and lead_parent.exploration_id != BASELINE_ID
        ):
            d_clauses.append(f"{pd:+d} total lines vs parent `#{lead_parent.exploration_id}`")
        if isinstance(bd := fp.get("delta_vs_baseline_lines"), int):
            d_clauses.append(f"{bd:+d} total lines vs `#0`")
        d_txt = f" ({', '.join(d_clauses)})" if d_clauses else ""
        out.append(
            f"- Codebase footprint on lead checkout `#{lead_item.exploration_id}`: {fp['source_files']} source file(s) "
            f"totaling {fp['total_lines']} lines{d_txt}, largest files: {top_txt}; `shared/` holds {fp['shared_files']} "
            f"file(s) ({fp['shared_total_lines']} lines){sh_txt}."
        )
        has_prior_review = bool(
            review_tree_delta and str(review_tree_delta.get("prior_tree_digest") or "").strip()
        )
        raw_changed_review = (
            review_tree_delta.get("changed_files")
            if isinstance(review_tree_delta, Mapping)
            else None
        )
        changed_review_set = (
            {str(p).split(" (", 1)[0].strip() for p in raw_changed_review if str(p).strip()}
            if isinstance(raw_changed_review, Sequence)
            and not isinstance(raw_changed_review, str | bytes)
            else set()
        )
        has_workspace_review_change = any(
            entry.startswith("ws:") or not entry.startswith("shared:")
            for entry in changed_review_set
        )
        skip_unchanged_subsystem_maps = (
            incremental_watchdog_turn and has_prior_review and not has_workspace_review_change
        )
        if not skip_unchanged_subsystem_maps:
            if isinstance(t_dirs := fp.get("touched_directories"), list) and t_dirs:
                dir_parts = [
                    f"`{e.get('directory') or '.'}` ({_coerce_int(e.get('sibling_files'))} sibling file(s), "
                    f"{_coerce_int(e.get('total_lines'))}L; top: "
                    f"{', '.join(f'`{fn}` {lc}L' for fn, lc in lf) if isinstance(lf := e.get('largest_files'), list) and lf else 'none'})"
                    for e in t_dirs
                    if isinstance(e, Mapping)
                ]
                if dir_parts:
                    out.append(f"- Touched subsystem directory structure: {'; '.join(dir_parts)}.")
            if touched_rels:
                cg = collect_subsystem_caller_graph(lead_ws, touched_rels)
                gp: list[str] = []
                if isinstance(up := cg.get("upstream_dependencies"), Sequence) and up:
                    gp.append("upstream local dependencies: " + ", ".join(f"`{d}`" for d in up))
                if isinstance(down := cg.get("downstream_callers"), Sequence) and down:
                    c_map = "; ".join(
                        f"`{s}` (`{o}`) -> {', '.join(f'`{c}`' for c in cs)}" for s, o, cs in down
                    )
                    gp.append(f"downstream callers/consumers: {c_map}")
                if gp:
                    out.append(
                        f"- Modified symbol call-chain map on lead checkout: {' | '.join(gp)}."
                    )
    elif shared_dir.is_dir():
        fp = collect_workspace_code_footprint(None, shared_directory=shared_dir)
        out.append(
            f"- Shared directory footprint: {fp['shared_files']} file(s) ({fp['shared_total_lines']} lines)."
        )

    if base_item is not None:
        leader_id = infer_primary_mature_leader_id(items) if mature_candidates else BASELINE_ID
        f_item = items_by_id.get(leader_id) if leader_id != BASELINE_ID else None
        if f_item is None or not f_item.exploration_id:
            if base_lines is not None:
                out.append(
                    f"- Cumulative frontier footprint vs `#0`: baseline `#0` holds {base_lines} lines "
                    f"across {base_files} source file(s) (0 promoted non-baseline `mature` nodes yet)."
                )
        else:
            cum_deltas = collect_item_workspace_deltas(pool, items_by_id, f_item, parent=base_item)
            c_add, c_rem = sum(a for _, a, _ in cum_deltas), sum(r for _, _, r in cum_deltas)
            _, f_lines = item_totals(f_item)
            loc_txt = (
                f"{base_lines}L -> {f_lines}L ({f_lines - base_lines:+d}L total LOC; +{c_add}/-{c_rem} diff lines across {len(cum_deltas)} file(s))"
                if base_lines is not None and f_lines is not None
                else f"net {c_add - c_rem:+d}L (+{c_add}/-{c_rem} lines across {len(cum_deltas)} file(s))"
            )
            mod_txt = (
                _cached_settled_item_diff(
                    pool,
                    items_by_id,
                    f_item,
                    "largest_mod",
                    lambda ws, bws, _bfp, _t, _pf: format_largest_modified_module(
                        ws, bws, cum_deltas
                    ),
                    parent=base_item,
                    use_patch=False,
                )
                if cum_deltas
                else "largest modified module: none (0 file diffs vs `#0`)"
            )
            out.append(
                f"- Cumulative frontier footprint vs `#0` (frontier `mature` `#{f_item.exploration_id}`): {loc_txt}; {mod_txt}."
            )

    pulse_by_item = {iid: p for p in reversed(pulses) for iid in p.item_ids}
    slot_entries: list[str] = []
    covered: set[str] = set()

    for item in items:
        eid = item.exploration_id
        if (
            not eid
            or eid == BASELINE_ID
            or item.status not in ACTIVE_EXPLORATION_STATUSES
            or not item.code_workspace_path
            or not Path(item.code_workspace_path).is_dir()
        ):
            continue
        bp = pulse_by_item.get(eid)
        if bp is not None:
            covered.add(bp.member)
        p_item = resolve_parent_exploration_item(item, items_by_id)
        b_tag = f"#{p_item.exploration_id}" if p_item and p_item.exploration_id else "HEAD"
        deltas = collect_item_workspace_deltas(pool, items_by_id, item, use_patch=False)
        add_n, rem_n = sum(a for _, a, _ in deltas), sum(r for _, _, r in deltas)
        owner = (
            f"`{bp.member}` on `#{eid}` (`{item.status}`)" if bp else f"`#{eid}` (`{item.status}`)"
        )
        top_d = max(deltas, key=lambda r: (r[1] + r[2], r[0]), default=None)
        top_c = f", top file `{top_d[0]}` (+{top_d[1]}/-{top_d[2]})" if top_d else ""
        slot_entries.append(
            _format_slot_delta_entry(
                f"{owner} vs `{b_tag}`",
                add_n,
                rem_n,
                len(deltas),
                int(bp.workspace_untracked_files) if bp else 0,
                top_c,
            )
        )
    for p in pulses:
        p_cnts = (
            p.workspace_files_changed,
            p.workspace_added_lines,
            p.workspace_deleted_lines,
            p.workspace_untracked_files,
        )
        if p.member not in covered and any(p_cnts):
            itag = f" on {', '.join(f'`#{i}`' for i in p.item_ids)}" if p.item_ids else ""
            slot_entries.append(
                _format_slot_delta_entry(
                    f"`{p.member}`{itag} (`{p.step or p.state}`)",
                    p_cnts[1],
                    p_cnts[2],
                    p_cnts[0],
                    p_cnts[3],
                )
            )
    if slot_entries:
        out.append(f"- Active slot `Base -> Current` code deltas: {'; '.join(slot_entries)}.")

    if review_tree_delta and (prev_d := str(review_tree_delta.get("prior_tree_digest") or "")):
        cur_d = str(review_tree_delta.get("tree_digest") or "")
        unchanged = _coerce_int(review_tree_delta.get("unchanged_count"))
        if cur_d == prev_d:
            out.append(
                f"- Tree digest since your last review (`{cur_d}`): 0 files changed ({unchanged} tracked workspace/`shared/` file(s) unchanged; skip re-reading untouched files)."
            )
        elif isinstance(changed := review_tree_delta.get("changed_files"), Sequence):
            shown = ", ".join(f"`{p}`" for p in list(changed)[:10]) or "none"
            more = f" (+{len(changed) - 10} more)" if len(changed) > 10 else ""
            out.append(
                f"- Tree digest delta since your last review (`{prev_d}` -> `{cur_d}`): {len(changed)} file(s) modified or added ({shown}{more}); {unchanged} file(s) unchanged."
            )
    return out
