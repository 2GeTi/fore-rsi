# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Subworkflow and inner-session discovery, attribution, and breadcrumb catalog tokens."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from forersi.config import WorkflowConfig
from forersi.sessions import location as _loc
from forersi.sessions.manager import resolve_session_storage
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.exploration_pool.task_state import read_task_stop
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeStore,
    resolve_session_knowledge_directory,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import is_owned_by_outer_session
from forersi.workflow_runtimes.subworkflows import SubworkflowBinding, discover_session_subworkflows
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "ChildSessionStatsCache",
    "InnerSessionSummary",
    "NodeInnerSession",
    "clean_node_id",
    "extract_managed_checkpoint_refs",
    "file_stat_signature",
    "format_inner_session_catalog_token",
    "parse_strict_int",
    "read_json_object",
    "resolve_node_inner_sessions",
    "resolve_session_ref_dir",
    "summarize_inner_sessions",
]

RSI_CHECKPOINT_KEYS = (
    "candidate_inner_sessions",
    "managed_inner_sessions",
    "active_inner_session",
    "observing_candidate_id",
)
type _WfPair = tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]
type _ChildMeta = tuple[str, str, str, int, int, int, bool]


@dataclass(frozen=True, slots=True)
class NodeInnerSession:
    name: str
    live: bool = False
    workflow_name: str = ""
    state: str = ""
    summary: str = ""
    directory: Path | None = None
    node_count: int = 0
    mature_count: int = 0
    knowledge_count: int = 0


@dataclass(frozen=True, slots=True)
class InnerSessionSummary:
    name: str
    directory: Path
    live: bool
    state: str
    node_ids: tuple[str, ...]
    primary_node_id: str | None
    primary_node_name: str
    inner_node_count: int
    inner_mature_count: int
    workflow_name: str = ""
    knowledge_count: int = 0
    summary: str = ""
    managed: bool = False
    actionable: bool = True
    completed: bool = False


@dataclass(frozen=True, slots=True)
class CachedChildStats:
    db_sig: tuple[tuple[int, int], tuple[int, int] | None] | None
    kb_sig: tuple[tuple[str, int, int], ...] | None
    stop_sig: tuple[int, int] | None
    total_nodes: int
    mature_nodes: int
    knowledge_count: int
    outcome_summary: str
    natural_stop_completed: bool = False


type ChildSessionStatsCache = dict[Path, CachedChildStats]


def parse_strict_int(raw: object) -> int | None:
    """Return `raw` as an `int` only when it is a non-boolean integer."""
    return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None


def clean_node_id(raw: object) -> str:
    """Normalize a raw exploration or candidate identifier by stripping whitespace and `#`."""
    return "" if (raw is None or isinstance(raw, bool)) else str(raw).strip().lstrip("#")


def file_stat_signature(path: Path | None) -> tuple[int, int] | None:
    if path is None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def extract_managed_checkpoint_refs(
    raw_checkpoint: Mapping[str, Any] | None,
) -> tuple[list[str], str | None]:
    if not isinstance(raw_checkpoint, Mapping):
        return ([], None)
    rm, ra = (
        raw_checkpoint.get("managed_inner_sessions"),
        raw_checkpoint.get("active_inner_session"),
    )
    managed = (
        [e.strip() for e in rm if isinstance(e, str) and e.strip()] if isinstance(rm, list) else []
    )
    return (managed, ra.strip() if isinstance(ra, str) and ra.strip() else None)


def resolve_session_ref_dir(
    raw_ref: str | None, *, session_root: Path, output_root: Path, sub_root: Path | None = None
) -> Path | None:
    if not raw_ref or not raw_ref.strip():
        return None
    tdir = _loc.resolve_sibling_or_subworkflow_session_dir(
        raw_ref, session_root=session_root, output_root=output_root, sub_root=sub_root
    )
    if tdir is None and (leaf := raw_ref.strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]):
        with suppress(OSError):
            cand = (resolve_session_storage(leaf, output_root).resolve() / leaf).resolve()
            if cand.is_dir():
                tdir = cand
        tdir = tdir or (output_root / leaf).resolve()
    return None if (tdir is None or tdir == session_root or not tdir.name) else tdir


def format_inner_session_catalog_token(summaries: Sequence[InnerSessionSummary]) -> str:
    return ";".join(
        f"{e.name.replace('|', '-').replace(';', '-')}|"
        f"{f'#{e.primary_node_id}' if e.primary_node_id is not None else ''}|"
        f"{'1' if e.live else ('2' if e.completed else '0')}"
        for e in summaries
    )


class _ChildMetaCache:
    """Per-call cache for child workflow records, SQLite/KB stats, and resolved metadata."""

    def __init__(
        self, sub_map: Mapping[str, SubworkflowBinding], stats_cache: ChildSessionStatsCache | None
    ) -> None:
        self.sub_map = sub_map
        self.stats_cache = stats_cache
        self.wf: dict[Path, _WfPair] = {}
        self.meta: dict[str, _ChildMeta] = {}

    def wf_pair(self, cdir: Path) -> _WfPair:
        if (hit := self.wf.get(cdir)) is None:
            hit = (
                _loc.read_session_workflow_record(cdir),
                WorkflowRunner.read_workflow_session(cdir),
            )
            self.wf[cdir] = hit
        return hit

    def child_meta(self, cname: str, cdir: Path | None) -> _ChildMeta:
        if (hit := self.meta.get(cname)) is not None:
            return hit
        b = self.sub_map.get(cname)
        if cdir is None or not cdir.is_dir():
            m: _ChildMeta = (
                b.workflow_name if b else "",
                b.state if b else "",
                b.summary if b else "",
                0,
                0,
                0,
                False,
            )
        else:
            rwf, owf = self.wf_pair(cdir)
            wf_n = str(
                (owf or {}).get("workflow_name")
                or (rwf or {}).get("workflow_name")
                or (b.workflow_name if b else "")
                or ""
            ).strip()
            st_v = (
                str(
                    (owf or {}).get("state")
                    or (rwf or {}).get("state")
                    or (b.state if b else "")
                    or "completed"
                )
                .strip()
                .lower()
            )
            st = _child_stats(cdir, self.stats_cache)
            sv = (b.summary if (b and b.summary) else "") or (
                st.outcome_summary if st_v != "running" else ""
            )
            m = (
                wf_n,
                st_v,
                sv,
                st.total_nodes,
                st.mature_nodes,
                st.knowledge_count,
                st.natural_stop_completed,
            )
        self.meta[cname] = m
        return m


def resolve_node_inner_sessions(
    session_directory: Path,
    items: Sequence[ExplorationItem],
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    stats_cache: ChildSessionStatsCache | None = None,
    discovered_subworkflows: Sequence[SubworkflowBinding] | None = None,
) -> dict[str, tuple[NodeInnerSession, ...]]:
    if not items:
        return {}
    sroot = session_directory.resolve()
    out_r = sroot.parent.resolve()
    ws_r = (sroot / WorkflowConfig.WORKSPACES_DIR_NAME).resolve()
    sub_r = (sroot / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    nids = {it.exploration_id for it in items if it.exploration_id is not None}
    ws_map: dict[Path, str] = {}
    for it in items:
        if it.exploration_id and it.code_workspace_path:
            with suppress(OSError):
                ws_map[Path(it.code_workspace_path).resolve()] = it.exploration_id
    subs = (
        tuple(discovered_subworkflows)
        if discovered_subworkflows is not None
        else discover_session_subworkflows(sroot)
    )
    has_rsi = isinstance(raw_checkpoint, Mapping) and any(
        k in raw_checkpoint for k in RSI_CHECKPOINT_KEYS
    )
    has_wf_ws = any((ws / "workflow.py").is_file() for ws in ws_map)
    if not has_rsi and not has_wf_ws and not subs:
        return {}

    cdirs = {s.name: s.directory.resolve() for s in subs}
    sub_map = {s.name: s for s in subs}
    explicit: dict[str, list[str]] = {}
    for s in subs:
        if s.node_id and s.node_id in nids:
            explicit.setdefault(s.node_id, []).append(s.name)
    excl = _excluded_refs(sroot, raw_checkpoint, out_r, sub_r)
    if isinstance(raw_checkpoint, Mapping):

        def _reg(ref: str | None, allow_excl: bool = False) -> str | None:
            td = resolve_session_ref_dir(ref, session_root=sroot, output_root=out_r, sub_root=sub_r)
            if td is None or (not allow_excl and td.name in excl):
                return None
            cdirs.setdefault(td.name, td)
            return td.name

        if isinstance(rmap := raw_checkpoint.get("candidate_inner_sessions"), Mapping):
            for rcid, rlist in rmap.items():
                cid = str(rcid).strip()
                if cid in nids and isinstance(rlist, list):
                    for e in rlist:
                        if isinstance(e, str) and (cn := _reg(e)):
                            explicit.setdefault(cid, []).append(cn)
        m_refs, a_ref = extract_managed_checkpoint_refs(raw_checkpoint)
        act_n = _reg(a_ref, True) if a_ref else None
        for e in m_refs:
            _reg(e, True)
        ro = raw_checkpoint.get("observing_candidate_id")
        obs = "" if (ro is None or isinstance(ro, bool)) else str(ro).strip()
        if obs in nids and act_n:
            explicit.setdefault(obs, []).append(act_n)
    if has_rsi or has_wf_ws:
        with suppress(OSError):
            for sib in sorted(out_r.iterdir()):
                if (
                    sib != sroot
                    and sib.name not in excl
                    and (sib / "runtime" / "workflow.json").is_file()
                ):
                    cdirs.setdefault(sib.name, sib.resolve())

    cache = _ChildMetaCache(sub_map, stats_cache)
    live_m, hist_m = _classify_candidates(sroot, cdirs, sub_map, nids, ws_map, ws_r, cache)
    out: dict[str, tuple[NodeInnerSession, ...]] = {}
    for cid in nids:
        seen, ordered = set(), []
        for is_lb, names in (
            (True, live_m.get(cid, ())),
            (False, hist_m.get(cid, ())),
            (False, explicit.get(cid, ())),
        ):
            for cn in names:
                if cn in seen:
                    continue
                seen.add(cn)
                wf_n, st_v, sv, tn, mn, kn, _ = cache.child_meta(cn, cdirs.get(cn))
                lf = is_lb or st_v == "running"
                ordered.append(
                    NodeInnerSession(
                        cn, lf, wf_n, "running" if lf else st_v, sv, cdirs.get(cn), tn, mn, kn
                    )
                )
        if ordered:
            out[cid] = tuple(ordered)
    return out


def summarize_inner_sessions(
    session_directory: Path,
    items: Sequence[ExplorationItem],
    raw_checkpoint: Mapping[str, Any] | None,
    node_inner_sessions: Mapping[str, Sequence[NodeInnerSession]],
    *,
    stats_cache: ChildSessionStatsCache | None = None,
    discovered_subworkflows: Sequence[SubworkflowBinding] | None = None,
) -> tuple[InnerSessionSummary, ...]:
    sroot = session_directory.resolve()
    subs = (
        tuple(discovered_subworkflows)
        if discovered_subworkflows is not None
        else discover_session_subworkflows(sroot)
    )
    has_m = isinstance(raw_checkpoint, Mapping) and bool(
        raw_checkpoint.get("active_inner_session") or raw_checkpoint.get("managed_inner_sessions")
    )
    if not node_inner_sessions and not has_m and not subs:
        return ()
    out_r, sub_r = sroot.parent.resolve(), (sroot / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    sub_map = {s.name: s for s in subs}
    tdirs: dict[str, Path] = {}

    def _reg(ref: str | None, exp_d: Path | None = None) -> str | None:
        if exp_d is not None and exp_d.is_dir() and exp_d != sroot:
            k = (ref or exp_d.name).strip() or exp_d.name
            tdirs.setdefault(k, exp_d.resolve())
            return k
        cd = resolve_session_ref_dir(ref, session_root=sroot, output_root=out_r, sub_root=sub_r)
        if cd is None or not cd.is_dir():
            return None
        tdirs.setdefault(cd.name, cd)
        return cd.name

    for s in subs:
        _reg(s.name, s.directory)
    known_m: dict[str, NodeInnerSession] = {}
    for entries in node_inner_sessions.values():
        for e in entries:
            known_m.setdefault(e.name, e)
            _reg(e.name, e.directory)

    has_rsi = isinstance(raw_checkpoint, Mapping) and any(
        k in raw_checkpoint for k in RSI_CHECKPOINT_KEYS
    )
    rm, ra = extract_managed_checkpoint_refs(raw_checkpoint)
    owned_rm = [
        e
        for e in rm
        if (
            cand := resolve_session_ref_dir(
                e, session_root=sroot, output_root=out_r, sub_root=sub_r
            )
        )
        is not None
        and is_owned_by_outer_session(cand, sroot)
    ]
    owned_ra = (
        ra
        if (
            ra is not None
            and (
                cand_a := resolve_session_ref_dir(
                    ra, session_root=sroot, output_root=out_r, sub_root=sub_r
                )
            )
            is not None
            and is_owned_by_outer_session(cand_a, sroot)
        )
        else None
    )
    m_order = list(dict.fromkeys(r for e in owned_rm if (r := _reg(e)) is not None))
    act_name = _reg(owned_ra) if owned_ra is not None else None
    if act_name and act_name not in m_order:
        m_order.append(act_name)
    m_set, act_m = set(m_order), act_name or (m_order[-1] if m_order else None)
    nested_sub_dirs: set[Path] = set()
    nested_owners: list[Path] = []
    if act_m and (ad := tdirs.get(act_m)) is not None and ad.resolve().parent != sub_r:
        nested_owners.append(ad)
    for mn in m_order:
        if mn != act_m and (md := tdirs.get(mn)) is not None and md.resolve().parent != sub_r:
            nested_owners.append(md)
    for owner_dir in nested_owners:
        for ns in discover_session_subworkflows(owner_dir):
            if ns.name in tdirs:
                continue
            if (reg_name := _reg(ns.name, ns.directory)) is not None:
                sub_map.setdefault(reg_name, ns)
                nested_sub_dirs.add(tdirs[reg_name].resolve())
    if not tdirs:
        return ()

    cache, prov, any_live_det = _ChildMetaCache(sub_map, stats_cache), [], False
    for cn, cdir in tdirs.items():
        bound, live_nid = [], None
        for cid in by_id:
            for e in node_inner_sessions.get(cid, ()):
                if e.name == cn:
                    if cid not in bound:
                        bound.append(cid)
                    if e.live:
                        live_nid = cid
        bs = sub_map.get(cn)
        if bs and bs.node_id and bs.node_id not in bound and bs.node_id in by_id:
            bound.append(bs.node_id)
        kn = known_m.get(cn)
        if kn is not None and kn.directory == cdir:
            wf_n, rst, stxt, tn, mn, kbn = (
                kn.workflow_name,
                kn.state,
                kn.summary,
                kn.node_count,
                kn.mature_count,
                kn.knowledge_count,
            )
            nat_done = _child_stats(cdir, stats_cache).natural_stop_completed
        else:
            wf_n, rst, stxt, tn, mn, kbn, nat_done = cache.child_meta(cn, cdir)

        live = rst == "running" or live_nid is not None
        state = "running" if live else (rst or "completed")
        nst = state.strip().lower()
        done = not live and (
            nst in ("completed", "stopped_condition") or (nst == "stopped" and nat_done)
        )
        pid = live_nid or (bound[-1] if bound else None)
        pname = by_id[pid].name if (pid and pid in by_id) else ""
        esum = (bs.summary if (bs and bs.summary) else "") or (stxt if not live else "")
        is_subwf = cdir.resolve().parent == sub_r or cdir.resolve() in nested_sub_dirs
        any_live_det = any_live_det or (live and not is_subwf)
        prov.append(
            InnerSessionSummary(
                cn,
                cdir,
                live,
                state,
                tuple(bound),
                pid,
                pname,
                tn,
                mn,
                wf_n,
                kbn,
                esum,
                cn in m_set,
                not is_subwf,
                done,
            )
        )

    out: list[InnerSessionSummary] = []
    for it in prov:
        act = (
            False
            if not it.actionable
            else (
                act_m is not None and it.name == act_m and (it.live or not any_live_det)
                if (has_rsi or act_m is not None)
                else (it.live or not any_live_det)
            )
        )
        out.append(it if it.actionable == act else replace(it, actionable=act))
    out.sort(
        key=lambda e: (
            0 if e.live else 1,
            0 if e.name == act_name else 1,
            -(
                int(e.primary_node_id)
                if (e.primary_node_id and e.primary_node_id.isdigit())
                else -1
            ),
            e.name,
        )
    )
    return tuple(out)


def _excluded_refs(
    sroot: Path, raw_ckpt: Mapping[str, Any] | None, out_r: Path, sub_r: Path
) -> set[str]:
    managed, mdirs = set(), []
    mr, ar = extract_managed_checkpoint_refs(raw_ckpt)
    for ref in (*([ar] if ar else ()), *mr):
        managed.add(Path(ref).name)
        rd = resolve_session_ref_dir(ref, session_root=sroot, output_root=out_r, sub_root=sub_r)
        if rd is not None and rd.is_dir():
            managed.add(rd.name)
            mdirs.append(rd)
    refs: set[str] = set()
    for owner in (sroot, *mdirs):
        wf = _loc.read_session_workflow_record(owner)
        if not isinstance(wf, Mapping):
            continue
        for key in ("references", "reference_sessions"):
            raw_refs = wf.get(key)
            for e in raw_refs if isinstance(raw_refs, list) else ():
                if isinstance(e, Mapping):
                    if s := str(e.get("name") or "").strip():
                        refs.add(s)
                    if d := str(e.get("directory") or "").strip():
                        refs.add(Path(d).name)
                elif isinstance(e, str) and e.strip():
                    refs.add(Path(e.strip()).name)
    return refs - managed


def _classify_candidates(
    sroot: Path,
    cdirs: Mapping[str, Path],
    sub_map: Mapping[str, SubworkflowBinding],
    nids: set[str],
    ws_map: Mapping[Path, str],
    ws_r: Path,
    cache: _ChildMetaCache,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    live_m: dict[str, list[str]] = {}
    hist_m: dict[str, list[str]] = {}

    def _m(spec: str) -> str | None:
        return _loc.match_session_workspace_node_id(
            spec,
            session_directory=sroot,
            workspaces_directory=ws_r,
            node_ids=nids,
            workspace_path_to_id=ws_map,
        )

    for cn, cdir in cdirs.items():
        if not cdir.is_dir():
            continue
        rwf, owf = cache.wf_pair(cdir)
        run = bool(owf and str(owf.get("state") or "") == "running")
        scid = _m(str(rwf.get("workflow_spec") or "")) if isinstance(rwf, Mapping) else None
        acid: str | None = None
        if isinstance(aw := read_json_object(cdir / "runtime" / "active_workflow.json"), Mapping):
            eff = str(
                aw.get("workflow_dir" if aw.get("status") == "active" else "fallback_dir") or ""
            )
            acid = _m(eff) if eff else None
        curr = acid or scid
        if curr is None and (b := sub_map.get(cn)) is not None and b.node_id in nids:
            curr = b.node_id
        if curr is not None:
            (live_m if run else hist_m).setdefault(curr, []).append(cn)
            if scid is not None and scid != curr:
                hist_m.setdefault(scid, []).append(cn)
        hf = cdir / "runtime" / "workflow_archive" / "history.jsonl"
        if hf.is_file():
            with suppress(OSError, ValueError):
                for ln in hf.read_text("utf-8").splitlines():
                    if not ln.strip() or not isinstance(row := json.loads(ln), Mapping):
                        continue
                    for k in (
                        "previous_workflow_spec",
                        "previous_workflow_dir",
                        "next_workflow_dir",
                    ):
                        if (hcid := _m(str(row.get(k) or ""))) is not None and hcid != curr:
                            hist_m.setdefault(hcid, []).append(cn)
    return live_m, hist_m


def _child_stats(sdir: Path, cache: ChildSessionStatsCache | None = None) -> CachedChildStats:
    db_p = sdir / "explorations" / "lineage.sqlite3"
    msig = file_stat_signature(db_p)
    db_sig = (msig, file_stat_signature(Path(f"{db_p}-wal"))) if msig else None
    kb_r = resolve_session_knowledge_directory(sdir)
    kb_store, kb_sig = None, None
    if kb_r.is_dir():
        with suppress(OSError, ValueError, TypeError, KeyError):
            kb_store = KnowledgeStore(sdir, directory=kb_r)
            kb_sig = kb_store.session_signature()
    stop_sig = file_stat_signature(sdir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "stop.json")
    hit = cache.get(sdir) if cache is not None else None
    if (
        hit is not None
        and hit.db_sig == db_sig
        and hit.kb_sig == kb_sig
        and hit.stop_sig == stop_sig
    ):
        return hit

    tn, mn, summ, kbn, done = 0, 0, "", 0, False
    if db_sig is not None:
        with suppress(OSError, sqlite3.Error, ValueError, TypeError, KeyError):
            c_items = ExplorationPool(sdir, read_only=True).list()
            tn = len(c_items)
            mat = [it for it in c_items if it.status == "mature"]
            mn = len(mat)
            if mat:
                summ = f"#{mat[-1].exploration_id} {mat[-1].name}".strip()
    if kb_store is not None:
        with suppress(OSError, ValueError, TypeError, KeyError):
            kbn = len(kb_store.list_session())
    if stop_sig is not None:
        with suppress(OSError, ValueError):
            stop = read_task_stop(sdir)
            done = bool(stop is not None and stop.is_natural_completion)
    res = CachedChildStats(db_sig, kb_sig, stop_sig, tn, mn, kbn, summ, done)
    if cache is not None:
        cache[sdir] = res
    return res
