# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only domain projections and incremental mtime caches for `sidecar-*` graphs and companion pools.

Projects the three general-purpose sidecar families (`sidecar-knowledge-{live,distill,survey}`,
`sidecar-checker`, and `sidecar-watchdog`) onto the shared `ExplorationGraph` and `AgentTeamGraph`
canvases without introducing parallel canvas widgets or UI-thread disk I/O:
- `KnowledgeCardNode`: 9-section knowledge articles grouped by `<category>` with Section 8 internal
  `.md` cross-link edges, runnable `<slug>/` script counts, and empirical vs prior provenance.
- `CheckerVerdictNode`: verified/in-review parent-child exploration verdict DAG (`adopted`,
  `stepping_stone`, `rejected`, `reviewing`) paired with `review_durations.jsonl` timings,
  standalone `--reference` verification reports, and verified knowledge batches.
- `WatchdogAuditNode`: real `#review_number` supervision timeline distinguishing circuit-breaker
  actions (`preempt_steer`, `queue_steer`, `kick_respawn`, `repair_pool`, `observe`) from periodic
  full-owner strategic reflection milestones.
- `TeamContextCard` & `CompanionSidecarBundle`: upstream/downstream collaboration cards for sidecar
  `AgentTeamGraph` views and live companion seat projection into parent session `AgentTeamSnapshot`s.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from forersi.agent_runtimes.base_runtime import (
    COMPLETED_WORKFLOW_TOKENS,
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
)
from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
from forersi.agent_runtimes.usage.store import (
    infer_role_name,
    parse_member_seat_and_generation,
    split_member_reference,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    comparison_baseline,
    group_measurements,
)
from forersi.sessions.location import read_session_workflow_record
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_SKY,
    COLOR_SLATE,
    clean_model_label,
    translate,
)
from forersi.ui.tui.work_progress.session.subworkflows import (
    file_stat_signature,
    read_json_object,
    resolve_session_ref_dir,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.exploration_pool.task_state import TASK_DIR_NAME, read_task_stop
from forersi.workflow_runtimes.handoffs.roster import (
    read_saved_role_quota_caps,
    reconcile_checkpoint_seat_rosters,
)
from forersi.workflow_runtimes.knowledge.shared_docs import count_cached_corpus_entries
from forersi.workflow_runtimes.knowledge.store import (
    INDEX_FILENAME,
    KNOWLEDGE_DIR_NAME,
    KnowledgeEntry,
    KnowledgeStore,
    parse_knowledge_markdown,
    resolve_session_knowledge_directory,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import resolve_cache_subdirs
from forersi.workflow_runtimes.subworkflows import resolve_enclosing_parent_session_dir

__all__ = [
    "CheckerVerdictNode",
    "CompanionSidecarBundle",
    "KnowledgeCardNode",
    "SidecarGraphPollCache",
    "SidecarViewProjection",
    "TeamContextCard",
    "WatchdogAuditNode",
    "build_own_sidecar_delivery_bundle",
    "companion_sidecar_stat_signature",
    "extract_watchdog_review_number",
    "read_companion_sidecar_bundle",
    "resolve_viewer_knowledge_directory",
]

type _SidecarFamily = Literal["knowledge", "checker", "watchdog"]
type _CheckerVerdictKind = Literal[
    "adopted",
    "stepping_stone",
    "rejected",
    "reviewing",
    "knowledge_verified",
]

_REPORT_NUMBER_RE = re.compile(r"^(?:(.+)-)?review-(\d+)\.md$")
_WATCHDOG_H1_RE = re.compile(
    r"^#\s+Watchdog\s+Review\s+#(\d+)(?:\s*\(`?([A-Za-z0-9_/-]+)`?\))?",
    flags=re.IGNORECASE,
)
_WATCHDOG_REFLECTION_TEXT_RE = re.compile(
    r"(?:strategic\s+reflection|wave-over-wave|supervision\s+spend\s+share"
    r"|战略反思|全局战略反思|波次迭代|监督花费占比|单节点净突破)",
    flags=re.IGNORECASE,
)
_WATCHDOG_ROUTINE_TEXT_RE = re.compile(
    r"(?:incremental\s+circuit-breaker|routine\s+wakeup|增量熔断|常规增量)",
    flags=re.IGNORECASE,
)
_CHECKER_NODE_VERDICT_H2_RE = re.compile(
    r"^##\s+Node\s+`?#([A-Za-z0-9][A-Za-z0-9._-]*)`?\s+\((APPROVED|REJECTED[^)]*)\)",
    flags=re.IGNORECASE,
)
_MARKDOWN_REL_MD_LINK_RE = re.compile(
    r"\[[^\[\]\n]+\]\(((?:\.\./|\./)?[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\.md|"
    r"(?:\.\./)?[a-z0-9][a-z0-9-]*\.md)\)"
)
_INLINE_REL_MD_RE = re.compile(r"`((?:\.\./|\./)?[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\.md)`")
_NODE_ID_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_/.-])#(\d{1,4})(?![A-Za-z0-9_.-])")
_SEAT_TOKEN_RE = re.compile(
    r"(?:[a-z][a-z0-9_-]*/)?((?:explorer|experimenter|checker|watchdog|knowledge|coordinator|supervisor|maintainer)"
    r"(?:-\d+){0,2})\b"
)
_BOILERPLATE_PAREN_RE = re.compile(r"[（(]内部团队已接手[^）)]*[）)][:：]?")
_LEADING_MD_DECORATION_RE = re.compile(r"^(?:#{1,6}\s+|[-*]\s+|\d+[.)]\s+)+")
_RELATED_WORK_HEADINGS: frozenset[str] = frozenset({"Related Work", "相关工作与知识关联"})
_EMPIRICAL_HEADINGS: frozenset[str] = frozenset(
    {
        "Experimental Setup",
        "Results and Boundaries",
        "Related Work",
        "实验环境与任务设定",
        "效果与边界",
        "相关工作与知识关联",
    }
)


@dataclass(frozen=True, slots=True)
class TeamContextCard:
    """Read-only upstream or downstream context card displayed inside sidecar `AgentTeamGraph`s."""

    column: Literal["upstream", "downstream"]
    group_title: str
    title: str
    header_left: str = ""
    header_right: str = ""
    status_glyph: str = "●"
    status_text: str = ""
    color: str = "default"
    working: bool = False
    muted: bool = False
    item_ids: tuple[str, ...] = ()
    click_action: str = ""


@dataclass(frozen=True, slots=True)
class KnowledgeCardNode:
    """Graph node representing one 9-section `<category>/<slug>.md` card in `sidecar-knowledge-*`."""

    entry: KnowledgeEntry
    script_names: tuple[str, ...] = ()
    related_rel_paths: tuple[str, ...] = ()
    empirical_node_ids: tuple[str, ...] = ()
    origin_kind: Literal["live", "distill", "survey"] = "live"
    curation_turn: int = 0
    verified_by_checker: bool = True

    @property
    def node_key(self) -> str:
        """Return unique graph key for layout, selection, and wire-highlighting."""
        return f"kb:{self.entry.relative_path}"

    @property
    def script_count(self) -> int:
        """Return number of runnable/companion files inside `<category>/<slug>/`."""
        return len(self.script_names)


@dataclass(frozen=True, slots=True)
class CheckerVerdictNode:
    """Graph node representing a reviewed/in-review `#ID` candidate or verified knowledge batch."""

    node_key: str
    verdict: _CheckerVerdictKind
    parent_keys: tuple[str, ...]
    title: str
    item: ExplorationItem | None = None
    knowledge_entry: KnowledgeEntry | None = None
    report_path: Path | None = None
    review_number: int | None = None
    verdict_reason: str = ""
    author_agent: str = ""
    author_model: str = ""
    checker_agent: str = ""
    checker_model: str = ""
    review_seconds: float | None = None
    adopted_conditions: tuple[str, ...] = ()
    knowledge_card_count: int = 0
    knowledge_script_count: int = 0

    @property
    def exploration_id(self) -> str | None:
        """Return underlying exploration `#ID` when backed by an `ExplorationItem`."""
        return self.item.exploration_id if self.item is not None else None


@dataclass(frozen=True, slots=True)
class WatchdogAuditNode:
    """Graph node representing one published Watchdog check-in or strategic reflection milestone."""

    report_path: Path
    review_number: int
    auditor_agent: str
    action: str
    is_intervention: bool
    is_reflection: bool
    reflection_cycle: int | None
    headline: str
    target_nodes: tuple[str, ...] = ()
    target_seats: tuple[str, ...] = ()

    @property
    def node_key(self) -> str:
        """Return unique graph key for selection and wire routing."""
        return f"wd:{self.report_path.name}"


@dataclass(frozen=True, slots=True)
class CompanionSidecarBundle:
    """Live companion sidecar member records and pulse notes folded into a parent session's team view."""

    raw_members: tuple[tuple[str, Mapping[str, Any]], ...] = ()
    workgroup_notes: tuple[tuple[str, str], ...] = ()
    workgroup_deliveries: tuple[tuple[str, int], ...] = ()
    checker_reviews_by_agent: tuple[tuple[str, int], ...] = ()
    active_checker_items_by_agent: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True, slots=True)
class _StandaloneNodeVerdict:
    """Parsed per-node blind verification outcome from a standalone `sidecar-checker` report."""

    exploration_id: str
    approved: bool
    reason: str
    checker_agent: str
    review_number: int
    report_path: Path


@dataclass(frozen=True, slots=True)
class SidecarViewProjection:
    """Immutable graph & lower-detail context polled off-thread when viewing a `sidecar-*` session."""

    family: _SidecarFamily
    mode: str
    target_session_directory: Path | None = None
    target_session_name: str = ""
    knowledge_nodes: tuple[KnowledgeCardNode, ...] = ()
    checker_nodes: tuple[CheckerVerdictNode, ...] = ()
    watchdog_nodes: tuple[WatchdogAuditNode, ...] = ()
    team_context_cards: tuple[TeamContextCard, ...] = ()
    target_items_by_id: Mapping[str, ExplorationItem] = field(default_factory=dict)
    target_baselines: Mapping[ComparisonKey, MeasuredBaseline] = field(default_factory=dict)
    target_record_paths: Mapping[str, tuple[Path, Path]] = field(default_factory=dict)

    def graph_signature(self) -> tuple[object, ...]:
        """Return structural equality key gating `ExplorationGraph` and `SessionViewSnapshot` redraws."""
        return (
            self.family,
            self.mode,
            self.target_session_name,
            self.knowledge_nodes,
            tuple(
                (
                    n.node_key,
                    n.verdict,
                    n.parent_keys,
                    n.title,
                    n.report_path,
                    n.review_number,
                    n.verdict_reason,
                    n.author_agent,
                    n.author_model,
                    n.checker_agent,
                    n.checker_model,
                    None if n.review_seconds is None else round(n.review_seconds),
                    n.adopted_conditions,
                    n.knowledge_card_count,
                    n.knowledge_script_count,
                )
                for n in self.checker_nodes
            ),
            self.watchdog_nodes,
            self.team_context_cards,
        )


def _classify_sidecar_workflow(
    workflow_name: str,
    session_directory: Path,
) -> tuple[_SidecarFamily, str] | None:
    """Classify `(workflow_name, session_directory)` into `(family, mode)` or `None`."""
    candidates = (workflow_name.strip().lower(), session_directory.name.strip().lower())
    for token in candidates:
        if token.startswith("sidecar-knowledge-distill"):
            return ("knowledge", "distill")
        if token.startswith("sidecar-knowledge-survey"):
            return ("knowledge", "survey")
        if token.startswith("sidecar-knowledge"):
            return ("knowledge", "live")
        if token.startswith("sidecar-checker"):
            return ("checker", "checker")
        if token.startswith("sidecar-watchdog"):
            return ("watchdog", "watchdog")
    return None


def resolve_viewer_knowledge_directory(
    session_directory: Path,
    raw_checkpoint: Mapping[str, object] | None = None,
    *,
    root_session_directory: Path | None = None,
) -> Path:
    """Resolve `knowledge/` for `ProgressDetails`, borrowing target knowledge only on `sidecar-checker`."""
    own_or_curated = resolve_session_knowledge_directory(session_directory, raw_checkpoint)
    if (own_or_curated / INDEX_FILENAME).is_file():
        return own_or_curated
    classified = _classify_sidecar_workflow("", session_directory)
    if classified is not None and classified[0] == "checker":
        target_dir = _resolve_sidecar_target_session_dir(
            session_directory,
            root_session_directory=root_session_directory or session_directory,
            raw_ckpt=raw_checkpoint,
        )
        if target_dir is not None:
            borrowed = (target_dir / KNOWLEDGE_DIR_NAME).resolve()
            if (borrowed / INDEX_FILENAME).is_file():
                return borrowed
    return own_or_curated


def extract_watchdog_review_number(report_path: Path, *, fallback: int = 1) -> int:
    """Extract the real published `#review_number` from `<agent>-review-<N>.md` in O(1)."""
    if match := _REPORT_NUMBER_RE.match(report_path.name):
        return int(match.group(2))
    return fallback


def _is_session_completed(target_dir: Path) -> bool:
    """Return `True` when `target_dir` recorded a completed workflow state or natural stop."""
    rec = read_session_workflow_record(target_dir)
    raw_state = (rec.get("state") or rec.get("status") or "") if isinstance(rec, Mapping) else ""
    state_token = str(raw_state).strip().lower()
    if state_token in COMPLETED_WORKFLOW_TOKENS:
        return True
    with suppress(OSError, ValueError):
        stop = read_task_stop(target_dir)
        if stop is not None and stop.is_natural_completion:
            return True
    return False


def read_companion_sidecar_bundle(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem],
    language: UiLanguage,
) -> CompanionSidecarBundle:
    """Read attached `subworkflows/sidecar-*` states for projection into a parent `AgentTeamSnapshot`."""
    resolved_parent = session_directory.resolve()
    sub_root = resolved_parent / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if not sub_root.is_dir():
        return CompanionSidecarBundle()
    parent_completed = _is_session_completed(resolved_parent)

    is_zh = language == "zh"
    raw_members: list[tuple[str, Mapping[str, Any]]] = []
    notes: dict[str, str] = {}
    deliveries: dict[str, int] = {}
    checker_reviews_by_agent: dict[str, int] = defaultdict(int)
    active_checker_items: dict[str, tuple[str, ...]] = {}

    for item in items:
        if item.checker_name and item.status in ("mature", "rejected", "retired"):
            _, bare_chk = split_member_reference(item.checker_name)
            if bare_chk:
                checker_reviews_by_agent[bare_chk] += 1

    sub_dirs: list[Path] = []
    with suppress(OSError):
        sub_dirs = sorted(p for p in sub_root.iterdir() if p.is_dir() and not p.is_symlink())
    for sub_dir in sub_dirs:
        classified = _classify_sidecar_workflow("", sub_dir)
        if classified is None:
            continue
        family, _ = classified
        sub_name = sub_dir.name
        ckpt = read_json_object(
            sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
        )
        states = read_json_object(sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json")
        raw_mem_entries: list[Mapping[str, Any]] = [
            raw_m
            for raw_m in (
                states.get("members", ())
                if isinstance(states, Mapping) and isinstance(states.get("members"), list)
                else ()
            )
            if isinstance(raw_m, Mapping)
        ]
        sub_recorded_pairs = {
            (str(m.get("workgroup") or "").strip(), str(m.get("agent") or "").strip())
            for m in raw_mem_entries
            if str(m.get("workgroup") or "").strip() and str(m.get("agent") or "").strip()
        }
        sub_discovered = discover_saved_members(sub_dir)
        sub_active_ckpt, sub_retired_ckpt = (
            reconcile_checkpoint_seat_rosters(
                ckpt,
                discovered_pairs=sub_discovered,
                recorded_state_pairs=sub_recorded_pairs,
                role_quota_caps=read_saved_role_quota_caps(sub_dir),
            )
            if isinstance(ckpt, Mapping)
            else (set(), set())
        )
        parent_states = read_json_object(
            resolved_parent / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        )
        parent_any_live = any(
            isinstance(pm, Mapping)
            and str(pm.get("state") or "ready") not in (PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
            for pm in (
                parent_states.get("members", ())
                if isinstance(parent_states, Mapping)
                and isinstance(parent_states.get("members"), list)
                else ()
            )
        )
        sub_any_live = parent_any_live or any(
            str(m.get("state") or "ready") not in (PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
            for m in raw_mem_entries
            if m.get("workgroup") and m.get("agent")
        )
        sub_completed = parent_completed or _is_session_completed(sub_dir)
        seen_sub_pairs: set[tuple[str, str]] = set()
        for raw_m in raw_mem_entries:
            wg = str(raw_m.get("workgroup") or "").strip()
            ag = str(raw_m.get("agent") or "").strip()
            if wg == "global" or not wg or not ag or (wg, ag) in seen_sub_pairs:
                continue
            seen_sub_pairs.add((wg, ag))
            entry_to_add: Mapping[str, Any] = raw_m
            if (
                str(raw_m.get("state") or "") == "retired"
                and not sub_completed
                and (wg, ag) in sub_active_ckpt
                and (wg, ag) not in sub_retired_ckpt
            ):
                entry_to_add = {
                    **raw_m,
                    "state": "sleeping" if sub_any_live else "paused",
                }
            elif (
                not sub_any_live
                and not sub_completed
                and (wg, ag) in sub_retired_ckpt
                and str(raw_m.get("state") or "") != "failed"
            ):
                entry_to_add = {**raw_m, "state": "retired"}
            raw_members.append((sub_name, entry_to_add))
            if (
                wg == "checkers"
                and str(entry_to_add.get("state") or "") in ("running", "queued")
                and str(entry_to_add.get("step") or "")
                not in ("check_knowledge", "check_reference_adoption")
            ):
                raw_ids = entry_to_add.get("item_ids")
                if isinstance(raw_ids, list):
                    clean_ids = tuple(str(x) for x in raw_ids if x is not None and str(x))
                    if clean_ids:
                        active_checker_items[ag] = clean_ids
        extra_sub_pairs = sorted(
            (
                sub_discovered
                | ((sub_active_ckpt - sub_retired_ckpt) if not sub_completed else set())
            )
            - seen_sub_pairs
        )
        for wg, ag in extra_sub_pairs:
            if wg == "global" or not wg or not ag:
                continue
            is_active_seat = (
                not sub_completed
                and (wg, ag) in sub_active_ckpt
                and (wg, ag) not in sub_retired_ckpt
            )
            synth_state = (
                ("sleeping" if sub_any_live else "paused") if is_active_seat else "retired"
            )
            raw_members.append(
                (
                    sub_name,
                    {
                        "workgroup": wg,
                        "agent": ag,
                        "role": infer_role_name(f"{wg}/{ag}", {}),
                        "state": synth_state,
                    },
                )
            )
        if family == "watchdog":
            pub_list = _read_published_report_names(session_directory)
            latest_rev = int(ckpt.get("review_number") or 0) if isinstance(ckpt, Mapping) else 0
            if pub_list:
                last_num = extract_watchdog_review_number(
                    Path(pub_list[-1]), fallback=len(pub_list)
                )
                latest_rev = max(latest_rev, last_num)
            interval = _resolve_watchdog_reflection_interval(session_directory, sub_dir, ckpt)
            deliveries["watchdogs"] = len(pub_list)
            if latest_rev > 0:
                if interval > 0:
                    notes["watchdogs"] = (
                        f"#{latest_rev}  每{interval}轮反思"
                        if is_zh
                        else f"#{latest_rev}  reflect/{interval}"
                    )
                else:
                    notes["watchdogs"] = f"#{latest_rev}"
        elif family == "knowledge":
            kb_entries = KnowledgeStore(session_directory).list_session()
            card_count = len(kb_entries)
            archived_count = 0
            if isinstance(ckpt, Mapping):
                raw_seen = ckpt.get("last_seen_settled_count")
                if isinstance(raw_seen, int) and not isinstance(raw_seen, bool):
                    archived_count = max(0, raw_seen)
                elif isinstance(raw_proc := ckpt.get("processed_node_ids"), list):
                    archived_count = len(raw_proc)
            settled_candidates = sum(
                1
                for it in items
                if it.exploration_id
                and it.exploration_id != BASELINE_ID
                and it.status in ("mature", "retired", "rejected")
            )
            deliveries["knowledge"] = card_count
            if settled_candidates > 0:
                done_n = min(settled_candidates, archived_count)
                notes["knowledge"] = (
                    f"已归档 {done_n}/{settled_candidates}"
                    if is_zh
                    else f"{done_n}/{settled_candidates} archived"
                )
            elif card_count > 0:
                notes["knowledge"] = f"已成卡 {card_count} 篇" if is_zh else f"{card_count} cards"
        elif family == "checker":
            durations = _read_checker_durations(sub_dir)
            for chk_ag, count in durations[1].items():
                checker_reviews_by_agent[chk_ag] = max(checker_reviews_by_agent[chk_ag], count)
            total_reviewed = sum(checker_reviews_by_agent.values())
            if total_reviewed > 0:
                deliveries["checkers"] = total_reviewed

    return CompanionSidecarBundle(
        raw_members=tuple(raw_members),
        workgroup_notes=tuple(notes.items()),
        workgroup_deliveries=tuple(deliveries.items()),
        checker_reviews_by_agent=tuple(checker_reviews_by_agent.items()),
        active_checker_items_by_agent=tuple(active_checker_items.items()),
    )


class SidecarGraphPollCache:
    """Per-session incremental cache computing `SidecarViewProjection` off the UI thread."""

    def __init__(self) -> None:
        """Initialize file-signature caches for sidecar articles, pools, and review/Watchdog `.md`s."""
        self._kb_card_cache: dict[
            Path, tuple[tuple[int, int], tuple[str, ...], tuple[str, ...]]
        ] = {}
        self._wd_node_cache: dict[
            tuple[Path, bool, bool | None, int, UiLanguage],
            tuple[tuple[int, int], WatchdogAuditNode],
        ] = {}
        self._chk_report_cache: dict[
            Path,
            tuple[tuple[int, int], str, int, tuple[_StandaloneNodeVerdict, ...], str],
        ] = {}
        self._pool_cache_by_dir: dict[
            Path,
            tuple[
                tuple[tuple[int, int], tuple[int, int] | None],
                tuple[ExplorationItem, ...],
                dict[str, ExplorationItem],
                dict[ComparisonKey, MeasuredBaseline],
                dict[str, tuple[Path, Path]],
            ],
        ] = {}

    def clear(self) -> None:
        """Reset cached target pool snapshots when rebinding viewed session directory."""
        self._pool_cache_by_dir.clear()

    def poll(
        self,
        *,
        session_directory: Path,
        root_session_directory: Path,
        workflow_name: str,
        raw_ckpt: Mapping[str, Any] | None,
        knowledge_entries: Sequence[KnowledgeEntry],
        report_paths: Sequence[Path],
        language: UiLanguage,
    ) -> SidecarViewProjection | None:
        """Build an immutable `SidecarViewProjection` when viewing a `sidecar-*` session, else `None`."""
        classified = _classify_sidecar_workflow(workflow_name, session_directory)
        if classified is None:
            return None
        family, mode = classified
        target_dir = _resolve_sidecar_target_session_dir(
            session_directory,
            root_session_directory=root_session_directory,
            raw_ckpt=raw_ckpt,
        )
        target_name = target_dir.name if target_dir is not None else ""
        target_items, target_by_id, target_baselines, target_records = self._read_target_pool(
            target_dir
        )
        is_nested_view = (
            resolve_enclosing_parent_session_dir(session_directory.resolve()) is not None
            or session_directory.resolve() != root_session_directory.resolve()
        )
        target_click_action = (
            "open_parent"
            if is_nested_view
            else ("open_target" if target_dir is not None and target_dir.is_dir() else "")
        )

        if family == "knowledge":
            return self._build_knowledge_projection(
                mode=mode,
                session_directory=session_directory,
                target_dir=target_dir,
                target_name=target_name,
                target_items=target_items,
                target_click_action=target_click_action,
                raw_ckpt=raw_ckpt,
                knowledge_entries=knowledge_entries,
                language=language,
            )
        if family == "checker":
            return self._build_checker_projection(
                session_directory=session_directory,
                target_dir=target_dir,
                target_name=target_name,
                target_items=target_items,
                target_by_id=target_by_id,
                target_baselines=target_baselines,
                target_records=target_records,
                target_click_action=target_click_action,
                raw_ckpt=raw_ckpt,
                knowledge_entries=knowledge_entries,
                report_paths=report_paths,
                language=language,
            )
        return self._build_watchdog_projection(
            session_directory=session_directory,
            target_dir=target_dir,
            target_name=target_name,
            target_items=target_items,
            target_click_action=target_click_action,
            raw_ckpt=raw_ckpt,
            report_paths=report_paths,
            language=language,
        )

    def _read_target_pool(
        self,
        target_dir: Path | None,
    ) -> tuple[
        tuple[ExplorationItem, ...],
        dict[str, ExplorationItem],
        dict[ComparisonKey, MeasuredBaseline],
        dict[str, tuple[Path, Path]],
    ]:
        """Read and cache `(items, items_by_id, baselines, record_paths)` from `target_dir`."""
        if target_dir is None or not target_dir.is_dir():
            return ((), {}, {}, {})
        resolved_target = target_dir.resolve()
        db_path = resolved_target / "explorations" / "lineage.sqlite3"
        main_sig = file_stat_signature(db_path)
        if main_sig is None:
            return ((), {}, {}, {})
        full_sig = (main_sig, file_stat_signature(Path(f"{db_path}-wal")))
        if (cached := self._pool_cache_by_dir.get(resolved_target)) is not None and cached[
            0
        ] == full_sig:
            return (cached[1], cached[2], cached[3], cached[4])

        loaded_list: list[ExplorationItem] = []
        record_paths: dict[str, tuple[Path, Path]] = {}
        with suppress(OSError, sqlite3.Error, ValueError):
            pool = ExplorationPool(resolved_target, read_only=True)
            loaded_list = pool.list()
            pool_root = pool.directory.resolve()
            for it in loaded_list:
                if it.exploration_id is not None:
                    record_paths[it.exploration_id] = (
                        pool.exploration_record_path(it.exploration_id, name=it.name),
                        pool_root,
                    )
        loaded_items = tuple(loaded_list)
        by_id = {it.exploration_id: it for it in loaded_items if it.exploration_id is not None}
        baseline_index, groups = group_measurements(loaded_list)
        baselines = {
            key: baseline
            for key, obs in groups.items()
            if (baseline := comparison_baseline(obs, baseline_index)) is not None
        }
        self._pool_cache_by_dir[resolved_target] = (
            full_sig,
            loaded_items,
            by_id,
            baselines,
            record_paths,
        )
        return (loaded_items, by_id, baselines, record_paths)

    def _build_knowledge_projection(
        self,
        *,
        mode: str,
        session_directory: Path,
        target_dir: Path | None,
        target_name: str,
        target_items: Sequence[ExplorationItem],
        target_click_action: str,
        raw_ckpt: Mapping[str, Any] | None,
        knowledge_entries: Sequence[KnowledgeEntry],
        language: UiLanguage,
    ) -> SidecarViewProjection:
        """Project 9-section knowledge cards, Section 8 cross-links, and 3-stage curation team cards."""
        is_zh = language == "zh"
        session_cards = [e for e in knowledge_entries if e.source == "session"]
        active_cards = session_cards or list(knowledge_entries)
        known_rel_paths = {e.relative_path for e in active_cards}
        curation_turn = (
            int(raw_ckpt.get("curation_turn_number") or 0)
            if isinstance(raw_ckpt, Mapping)
            and isinstance(raw_ckpt.get("curation_turn_number"), int)
            else 0
        )
        origin_literal: Literal["live", "distill", "survey"] = (
            "distill" if mode == "distill" else ("survey" if mode == "survey" else "live")
        )

        card_nodes: list[KnowledgeCardNode] = []
        total_scripts = 0
        for entry in active_cards:
            scripts = tuple(Path(asset.relative_path).name for asset in entry.companion_assets)
            total_scripts += len(scripts)
            related, empirical_ids = self._parse_card_links_and_nodes(entry, known_rel_paths)
            card_nodes.append(
                KnowledgeCardNode(
                    entry=entry,
                    script_names=scripts,
                    related_rel_paths=related,
                    empirical_node_ids=empirical_ids,
                    origin_kind=origin_literal,
                    curation_turn=curation_turn,
                    verified_by_checker=True,
                )
            )

        archived_count = 0
        if isinstance(raw_ckpt, Mapping):
            raw_seen = raw_ckpt.get("last_seen_settled_count")
            if isinstance(raw_seen, int) and not isinstance(raw_seen, bool):
                archived_count = max(0, raw_seen)
            elif isinstance(raw_proc := raw_ckpt.get("processed_node_ids"), list):
                archived_count = len(raw_proc)
        settled_nodes = [
            it
            for it in target_items
            if it.exploration_id
            and it.exploration_id != BASELINE_ID
            and it.status in ("mature", "retired", "rejected")
        ]
        mature_nodes = [it for it in settled_nodes if it.status == "mature"]
        pending_batch = max(0, len(settled_nodes) - archived_count)

        if origin_literal == "live":
            src_title = target_name or translate("Parent session", language)
            src_header_left = translate("Empirical stream", language)
            src_header_right = (
                f"{len(mature_nodes)} {translate('Mature', language)}"
                if mature_nodes
                else f"{len(target_items)} {translate('nodes', language)}"
            )
            src_status = (
                f"已归档 {min(len(settled_nodes), archived_count)}/{len(settled_nodes)} 节点"
                + (f"  待整理 {pending_batch}" if pending_batch > 0 else "")
                if is_zh
                else f"Curated {min(len(settled_nodes), archived_count)}/{len(settled_nodes)} nodes"
                + (f"  {pending_batch} new" if pending_batch > 0 else "")
            )
            src_action = target_click_action
        elif origin_literal == "distill":
            ref_dirs = _resolve_sidecar_reference_dirs(session_directory, raw_ckpt)
            ref_names = _extract_reference_names(session_directory, raw_ckpt) or tuple(
                d.name for d in ref_dirs
            )
            agg_nodes = 0
            agg_mature = 0
            for r_dir in ref_dirs or ((target_dir,) if target_dir is not None else ()):
                r_items, _, _, _ = self._read_target_pool(r_dir)
                agg_nodes += len(r_items)
                agg_mature += sum(1 for it in r_items if it.status == "mature")
            src_title = (
                ", ".join(ref_names[:2]) + (f" +{len(ref_names) - 2}" if len(ref_names) > 2 else "")
                if ref_names
                else (target_name or translate("Reference sessions", language))
            )
            src_header_left = translate("Reference archive", language)
            src_header_right = (
                f"{len(ref_names)} 场会话"
                if (is_zh and ref_names)
                else (f"{len(ref_names)} runs" if ref_names else "")
            )
            src_status = (
                (
                    f"共 {agg_nodes} 节点（{agg_mature} 已成熟）"
                    if agg_mature > 0
                    else f"跨分支对照提炼（{agg_nodes} 节点）"
                )
                if (is_zh and agg_nodes > 0)
                else (
                    (
                        f"{agg_nodes} nodes ({agg_mature} mature)"
                        if agg_mature > 0
                        else f"Cross-branch distillation ({agg_nodes} nodes)"
                    )
                    if agg_nodes > 0
                    else translate("Completed session distillation", language)
                )
            )
            src_action = target_click_action
        else:
            lit_dir, repos_dir = resolve_cache_subdirs(session_directory)
            disk_lit, disk_repos = count_cached_corpus_entries(
                literature_dir=lit_dir,
                repos_dir=repos_dir,
            )
            ckpt_lit = (
                len(raw_lit)
                if isinstance(raw_ckpt, Mapping)
                and isinstance(raw_lit := raw_ckpt.get("cached_literature"), list)
                else 0
            )
            ckpt_repos = (
                len(raw_repos)
                if isinstance(raw_ckpt, Mapping)
                and isinstance(raw_repos := raw_ckpt.get("cached_repos"), list)
                else 0
            )
            topics_n = (
                len(raw_topics)
                if isinstance(raw_ckpt, Mapping)
                and isinstance(raw_topics := raw_ckpt.get("screened_topics"), list)
                else 0
            )
            cache_lit = max(disk_lit, ckpt_lit)
            cache_repos = max(disk_repos, ckpt_repos)
            src_title = "多源文献与开源仓库缓存" if is_zh else "Primary literature & source cache"
            src_header_left = translate("Survey sources", language)
            src_header_right = (
                (
                    f"{topics_n} 主题"
                    if topics_n > 0
                    else (
                        f"{cache_lit + cache_repos} 份源" if (cache_lit + cache_repos) > 0 else ""
                    )
                )
                if is_zh
                else (
                    f"{topics_n} topics"
                    if topics_n > 0
                    else (
                        f"{cache_lit + cache_repos} sources"
                        if (cache_lit + cache_repos) > 0
                        else ""
                    )
                )
            )
            src_status = (
                f"文献 {cache_lit} 篇  源码仓 {cache_repos} 个"
                if (is_zh and (cache_lit or cache_repos))
                else (
                    f"{cache_lit} papers  {cache_repos} repos"
                    if (cache_lit or cache_repos)
                    else translate("Multi-source literature & code survey", language)
                )
            )
            src_action = "detail_tab:shared-tab" if (session_directory / "shared").is_dir() else ""

        categories_count = len({n.entry.category for n in card_nodes})
        kb_dir = resolve_session_knowledge_directory(session_directory, raw_ckpt)
        out_title = (
            f"{kb_dir.parent.name}/knowledge" if kb_dir.name == KNOWLEDGE_DIR_NAME else kb_dir.name
        )
        out_header_right = (
            f"第 {curation_turn} 轮"
            if (is_zh and curation_turn > 0)
            else (f"Turn {curation_turn}" if curation_turn > 0 else "")
        )
        out_status = (
            f"{len(card_nodes)} 篇九小节卡  {categories_count} 分类  +{total_scripts} 脚本"
            if is_zh
            else f"{len(card_nodes)} cards  {categories_count} topics  +{total_scripts} scripts"
        )

        context_cards = (
            TeamContextCard(
                column="upstream",
                group_title="Upstream input",
                title=src_title,
                header_left=src_header_left,
                header_right=src_header_right,
                status_glyph="●" if pending_batch > 0 else "✓",
                status_text=src_status,
                color=COLOR_SKY if pending_batch > 0 else COLOR_BLUE,
                muted=False,
                click_action=src_action,
            ),
            TeamContextCard(
                column="downstream",
                group_title="Verification & cards",
                title=out_title,
                header_left="✓ Checker" if card_nodes else translate("Knowledge", language),
                header_right=out_header_right,
                status_glyph="✓" if card_nodes else "◌",
                status_text=out_status,
                color=COLOR_GREEN if card_nodes else COLOR_SLATE,
                muted=not bool(card_nodes),
                click_action="detail_tab:knowledge-tab" if card_nodes else "",
            ),
        )
        return SidecarViewProjection(
            family="knowledge",
            mode=mode,
            target_session_directory=target_dir,
            target_session_name=target_name,
            knowledge_nodes=tuple(card_nodes),
            team_context_cards=context_cards,
        )

    def _build_checker_projection(
        self,
        *,
        session_directory: Path,
        target_dir: Path | None,
        target_name: str,
        target_items: Sequence[ExplorationItem],
        target_by_id: Mapping[str, ExplorationItem],
        target_baselines: Mapping[ComparisonKey, MeasuredBaseline],
        target_records: Mapping[str, tuple[Path, Path]],
        target_click_action: str,
        raw_ckpt: Mapping[str, Any] | None,
        knowledge_entries: Sequence[KnowledgeEntry],
        report_paths: Sequence[Path],
        language: UiLanguage,
    ) -> SidecarViewProjection:
        """Project attached or standalone `--reference` blind reviews for `sidecar-checker`."""
        is_zh = language == "zh"
        is_attached = resolve_enclosing_parent_session_dir(session_directory.resolve()) is not None
        durations_by_item, _ = _read_checker_durations(session_directory)
        states = read_json_object(
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        )
        live_reviewing_by_item: dict[str, tuple[str, str]] = {}
        checker_models_by_agent: dict[str, str] = {}
        latest_checker_agent = ""
        latest_checker_gen = (-1, -1)
        if isinstance(states, Mapping) and isinstance(mem_list := states.get("members"), list):
            for raw_m in mem_list:
                if not isinstance(raw_m, Mapping):
                    continue
                ag = str(raw_m.get("agent") or "").strip()
                wg = str(raw_m.get("workgroup") or "").strip()
                mdl = clean_model_label(str(raw_m.get("model") or ""))
                if ag and mdl:
                    checker_models_by_agent[ag] = mdl
                if wg == "checkers" and ag:
                    _, seat_n, gen_n = parse_member_seat_and_generation(ag)
                    if (int(raw_m.get("state") != "retired"), gen_n, -seat_n) > (
                        latest_checker_gen[0],
                        latest_checker_gen[1],
                        0,
                    ):
                        latest_checker_gen = (int(raw_m.get("state") != "retired"), gen_n)
                        latest_checker_agent = ag
                if str(raw_m.get("state") or "") not in ("running", "queued"):
                    continue
                raw_ids = raw_m.get("item_ids")
                if isinstance(raw_ids, list):
                    for rid in raw_ids:
                        if rid is not None and str(rid):
                            live_reviewing_by_item[str(rid)] = (ag, mdl)
        if not latest_checker_agent and isinstance(raw_ckpt, Mapping):
            raw_ck = str(raw_ckpt.get("checker_name") or "").strip()
            if raw_ck:
                _, bare_ck = split_member_reference(raw_ck)
                latest_checker_agent = bare_ck or raw_ck

        standalone_by_id: dict[str, _StandaloneNodeVerdict] = {}
        unmatched_reports: list[tuple[Path, str, int, str]] = []
        if not is_attached:
            for idx, r_path in enumerate(report_paths):
                chk_ag, rev_num, parsed_verdicts, report_title = (
                    self._parse_standalone_checker_report(
                        r_path,
                        fallback_number=idx + 1,
                    )
                )
                if parsed_verdicts:
                    for sv in parsed_verdicts:
                        standalone_by_id[sv.exploration_id] = sv
                else:
                    unmatched_reports.append((r_path, chk_ag, rev_num, report_title))

        included_ids: set[str] = set()
        reviewed_items: list[ExplorationItem] = []
        for item in target_items:
            eid = item.exploration_id
            if eid is None:
                continue
            if is_attached:
                in_live_review = (
                    eid in live_reviewing_by_item or item.status == "pending_confirmation"
                )
                was_checked = (
                    bool(item.checker_name)
                    or eid in durations_by_item
                    or item.status in ("mature", "rejected")
                )
            else:
                in_live_review = eid in live_reviewing_by_item
                was_checked = eid in standalone_by_id
            if in_live_review or was_checked:
                included_ids.add(eid)
                reviewed_items.append(item)

        def nearest_included_ancestors(item: ExplorationItem) -> tuple[str, ...]:
            resolved: list[str] = []
            for direct_pid in item.parent_exploration_ids:
                if direct_pid in included_ids:
                    key = f"chk:{direct_pid}"
                    if key not in resolved:
                        resolved.append(key)
                    continue
                queue = [direct_pid]
                seen: set[str] = set()
                while queue:
                    anc_id = queue.pop(0)
                    if anc_id in seen:
                        continue
                    seen.add(anc_id)
                    if anc_id in included_ids:
                        key = f"chk:{anc_id}"
                        if key not in resolved:
                            resolved.append(key)
                    elif (anc_item := target_by_id.get(anc_id)) is not None:
                        queue.extend(anc_item.parent_exploration_ids)
            return tuple(resolved)

        verdict_nodes: list[CheckerVerdictNode] = []
        adopted_total = 0
        stepping_total = 0
        rejected_total = 0
        pending_ids: list[str] = []

        for item in reviewed_items:
            eid = item.exploration_id
            assert eid is not None
            live_chk = live_reviewing_by_item.get(eid)
            dur_entry = durations_by_item.get(eid)
            standalone_v = standalone_by_id.get(eid)
            report_path: Path | None = None
            review_num: int | None = None
            verdict_reason = ""

            if live_chk is not None or (is_attached and item.status == "pending_confirmation"):
                verdict: _CheckerVerdictKind = "reviewing"
                pending_ids.append(eid)
            elif not is_attached and standalone_v is not None:
                report_path = standalone_v.report_path
                review_num = standalone_v.review_number
                verdict_reason = standalone_v.reason
                if standalone_v.approved:
                    if eid == BASELINE_ID or item.adopted_conditions:
                        verdict = "adopted"
                        adopted_total += 1
                    else:
                        verdict = "stepping_stone"
                        stepping_total += 1
                else:
                    verdict = "rejected"
                    rejected_total += 1
            elif item.status == "mature":
                if eid == BASELINE_ID or item.adopted_conditions:
                    verdict = "adopted"
                    adopted_total += 1
                else:
                    verdict = "stepping_stone"
                    stepping_total += 1
            else:
                verdict = "rejected"
                rejected_total += 1

            _, author_ag = split_member_reference(item.explorer_name)
            _, saved_chk_ag = split_member_reference(item.checker_name)
            if live_chk is not None:
                chk_ag = live_chk[0]
                chk_mdl = live_chk[1] or checker_models_by_agent.get(chk_ag, "")
            elif standalone_v is not None:
                chk_ag = standalone_v.checker_agent
                chk_mdl = checker_models_by_agent.get(chk_ag, "") or (
                    dur_entry[1] if dur_entry is not None else ""
                )
            else:
                chk_ag = saved_chk_ag or (dur_entry[0] if dur_entry is not None else "")
                chk_mdl = clean_model_label(item.checker_model) or (
                    dur_entry[1] if dur_entry is not None else ""
                )

            review_sec = dur_entry[2] if dur_entry is not None else None
            verdict_nodes.append(
                CheckerVerdictNode(
                    node_key=f"chk:{eid}",
                    verdict=verdict,
                    parent_keys=nearest_included_ancestors(item),
                    title=item.name,
                    item=item,
                    report_path=report_path,
                    review_number=review_num,
                    verdict_reason=verdict_reason,
                    author_agent=author_ag or (item.explorer_name or ""),
                    author_model=clean_model_label(item.explorer_model),
                    checker_agent=chk_ag,
                    checker_model=chk_mdl,
                    review_seconds=review_sec,
                    adopted_conditions=tuple(item.adopted_conditions),
                )
            )

        # Preserve any standalone summary verification report that did not enumerate `#ID` headings.
        for r_path, chk_ag, rev_num, report_title in unmatched_reports:
            verdict_nodes.append(
                CheckerVerdictNode(
                    node_key=f"chk-rep:{r_path.name}",
                    verdict="adopted",
                    parent_keys=(),
                    title=report_title,
                    report_path=r_path,
                    review_number=rev_num,
                    checker_agent=chk_ag,
                    checker_model=checker_models_by_agent.get(chk_ag, ""),
                )
            )

        session_kb = [e for e in knowledge_entries if e.source == "session"]
        if not session_kb and is_attached and target_dir is not None:
            session_kb = KnowledgeStore(target_dir).list_session()
        if session_kb and is_attached:
            kb_scripts = sum(len(e.companion_assets) for e in session_kb)
            anchor_parent = ("chk:0",) if "0" in included_ids else ()
            kb_author = _resolve_companion_knowledge_agent(target_dir)
            verdict_nodes.append(
                CheckerVerdictNode(
                    node_key="chk-kb:session",
                    verdict="knowledge_verified",
                    parent_keys=anchor_parent,
                    title=(
                        f"九小节本场知识库盲审通过（{len(session_kb)} 篇卡片）"
                        if is_zh
                        else f"Verified 9-section session knowledge ({len(session_kb)} cards)"
                    ),
                    knowledge_entry=session_kb[0],
                    author_agent=kb_author,
                    checker_agent=latest_checker_agent or "checker-1",
                    knowledge_card_count=len(session_kb),
                    knowledge_script_count=kb_scripts,
                )
            )

        total_settled = adopted_total + stepping_total + rejected_total
        if pending_ids:
            queue_status = (
                f"在审 {', '.join('#' + pid for pid in pending_ids[:3])}  已裁决 {total_settled}"
                if is_zh
                else f"In review {', '.join('#' + pid for pid in pending_ids[:3])}  {total_settled} settled"
            )
        elif total_settled > 0 or is_attached:
            queue_status = (
                f"已通过 {adopted_total}  垫脚石 {stepping_total}"
                + (f"  未通过 {rejected_total}" if rejected_total else "")
                if is_zh
                else f"{adopted_total} adopted  {stepping_total} step"
                + (f"  {rejected_total} rejected" if rejected_total else "")
            )
        else:
            cand_n = len(target_items)
            queue_status = (
                f"独立盲审目标（共 {cand_n} 节点）"
                if is_zh
                else f"Standalone audit target ({cand_n} nodes)"
            )

        team_cards: list[TeamContextCard] = [
            TeamContextCard(
                column="upstream",
                group_title="Pending review queue",
                title=target_name or translate("Candidate queue", language),
                header_left=translate("Node verification", language),
                header_right=(
                    f"待审 {len(pending_ids)}"
                    if (is_zh and pending_ids)
                    else (f"{len(pending_ids)} active" if pending_ids else "")
                ),
                status_glyph="●" if pending_ids else ("✓" if total_settled > 0 else "◌"),
                status_text=queue_status,
                color=COLOR_SKY
                if pending_ids
                else (COLOR_GREEN if total_settled > 0 else COLOR_BLUE),
                working=bool(pending_ids),
                item_ids=tuple(pending_ids),
                click_action=target_click_action,
            )
        ]
        if session_kb and is_attached:
            kb_scripts = sum(len(e.companion_assets) for e in session_kb)
            team_cards.append(
                TeamContextCard(
                    column="upstream",
                    group_title="Pending review queue",
                    title="本场九小节知识校验" if is_zh else "9-section knowledge review",
                    header_left=translate("Knowledge", language),
                    header_right=f"{len(session_kb)} 篇" if is_zh else f"{len(session_kb)} cards",
                    status_glyph="✓",
                    status_text=(
                        f"{len(session_kb)} 篇结构与链接全绿  +{kb_scripts} 脚本"
                        if is_zh
                        else f"{len(session_kb)} verified cards  +{kb_scripts} scripts"
                    ),
                    color=COLOR_BLUE,
                    click_action="detail_tab:knowledge-tab",
                )
            )
        if not is_attached and report_paths:
            latest_verif = (
                int(raw_ckpt.get("verification_number") or len(report_paths))
                if isinstance(raw_ckpt, Mapping)
                else len(report_paths)
            )
            team_cards.append(
                TeamContextCard(
                    column="downstream",
                    group_title="Verification & cards",
                    title="独立盲审裁决报告" if is_zh else "Blind verification reports",
                    header_left=translate("Review report", language),
                    header_right=f"#{latest_verif}",
                    status_glyph="✓",
                    status_text=(
                        f"已发布 {len(report_paths)} 份报告（核验 {total_settled} 节点）"
                        if is_zh
                        else f"{len(report_paths)} reports ({total_settled} nodes audited)"
                    ),
                    color=COLOR_GREEN,
                    click_action="detail_tab:watchdog-tab",
                )
            )

        return SidecarViewProjection(
            family="checker",
            mode="checker",
            target_session_directory=target_dir,
            target_session_name=target_name,
            checker_nodes=tuple(verdict_nodes),
            team_context_cards=tuple(team_cards),
            target_items_by_id=target_by_id,
            target_baselines=target_baselines,
            target_record_paths=target_records,
        )

    def _build_watchdog_projection(
        self,
        *,
        session_directory: Path,
        target_dir: Path | None,
        target_name: str,
        target_items: Sequence[ExplorationItem],
        target_click_action: str,
        raw_ckpt: Mapping[str, Any] | None,
        report_paths: Sequence[Path],
        language: UiLanguage,
    ) -> SidecarViewProjection:
        """Project Watchdog supervision & reflection timeline and live target-session pulse cards."""
        is_zh = language == "zh"
        wd_owner_dir = (
            target_dir
            if (
                target_dir
                and (target_dir / "watchdog").is_dir()
                and not (session_directory / "watchdog" / "published.json").is_file()
            )
            else session_directory
        )
        interventions_set = set(_read_intervention_report_names(wd_owner_dir))
        refl_interval = _resolve_watchdog_reflection_interval(
            target_dir or session_directory,
            session_directory,
            raw_ckpt,
        )
        history_reflections: dict[int, bool] = {}
        if isinstance(raw_ckpt, Mapping) and isinstance(
            hist := raw_ckpt.get("checkin_history"), list
        ):
            for entry in hist:
                if isinstance(entry, Mapping) and isinstance(entry.get("review_number"), int):
                    history_reflections[int(entry["review_number"])] = bool(
                        entry.get("is_reflection")
                    )

        raw_nodes: list[WatchdogAuditNode] = []
        for idx, path in enumerate(report_paths):
            is_interv = path.name in interventions_set
            expected_num = extract_watchdog_review_number(path, fallback=idx + 1)
            raw_nodes.append(
                self._parse_watchdog_report_node(
                    path,
                    fallback_number=expected_num,
                    is_intervention=is_interv,
                    reflection_interval=refl_interval,
                    history_flag=history_reflections.get(expected_num),
                    language=language,
                )
            )

        audit_nodes: list[WatchdogAuditNode] = []
        refl_counter = 0
        for node in raw_nodes:
            if node.is_reflection:
                refl_counter += 1
                if node.reflection_cycle != refl_counter:
                    node = WatchdogAuditNode(
                        report_path=node.report_path,
                        review_number=node.review_number,
                        auditor_agent=node.auditor_agent,
                        action=node.action,
                        is_intervention=node.is_intervention,
                        is_reflection=True,
                        reflection_cycle=refl_counter,
                        headline=node.headline,
                        target_nodes=node.target_nodes,
                        target_seats=node.target_seats,
                    )
            audit_nodes.append(node)

        mature_n = sum(1 for it in target_items if it.status == "mature")
        running_ids = [
            it.exploration_id
            for it in target_items
            if it.exploration_id and it.status == "experimenting"
        ]
        queued_ids = [
            it.exploration_id
            for it in target_items
            if it.exploration_id and it.status == "queued_for_experiment"
        ]
        exploring_n = sum(1 for it in target_items if it.status == "exploring")

        target_states = (
            read_json_object(target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json")
            if target_dir is not None
            else None
        )
        lease_units: list[str] = []
        if isinstance(target_states, Mapping) and isinstance(
            leases := target_states.get("hardware_leases"), list
        ):
            for ls in leases:
                if isinstance(ls, Mapping):
                    lid = str(ls.get("item_id") or "")
                    if lid and lid not in running_ids:
                        running_ids.append(lid)
                    if isinstance(us := ls.get("units"), list):
                        for u in us:
                            if u and str(u) not in lease_units:
                                lease_units.append(str(u))

        latest_num = (
            audit_nodes[-1].review_number
            if audit_nodes
            else (int(raw_ckpt.get("review_number") or 0) if isinstance(raw_ckpt, Mapping) else 0)
        )
        posture = (
            str(raw_ckpt.get("horizon_mode") or "normal")
            if isinstance(raw_ckpt, Mapping)
            else "normal"
        )
        snoozed_count = (
            len(raw_snoozed)
            if isinstance(raw_ckpt, Mapping)
            and isinstance(raw_snoozed := raw_ckpt.get("snoozed_member_steps"), Mapping)
            else 0
        )
        next_refl = ((latest_num // refl_interval) + 1) * refl_interval if refl_interval > 0 else 0
        interv_count = sum(1 for n in audit_nodes if n.is_intervention)

        pulse_title = target_name or translate("Monitored target session", language)
        frontier_status = (
            f"已成熟 {mature_n}/{len(target_items)} 节点  探索中 {exploring_n}"
            if is_zh
            else f"{mature_n}/{len(target_items)} mature  {exploring_n} exploring"
        )
        if running_ids:
            run_tag = ", ".join(f"#{rid}" for rid in running_ids[:2])
            q_tag = (
                (f"  排队 {len(queued_ids)}" if is_zh else f"  {len(queued_ids)} queued")
                if queued_ids
                else ""
            )
            queue_status = f"实验中 {run_tag}{q_tag}" if is_zh else f"Running {run_tag}{q_tag}"
            queue_color = COLOR_SKY
        elif queued_ids:
            q_list = ", ".join(f"#{qid}" for qid in queued_ids[:3])
            queue_status = f"排队待测 {q_list}" if is_zh else f"Queued {q_list}"
            queue_color = COLOR_AMBER
        else:
            queue_status = "评测队列空闲" if is_zh else "Evaluation queue idle"
            queue_color = COLOR_GREEN

        posture_zh = {"tight": "紧盯", "normal": "常规脉冲", "relaxed": "宽距静默"}.get(
            posture, posture
        )
        cadence_status = (
            (
                f"{posture_zh}  每{refl_interval}轮反思  下次 #{next_refl}"
                if refl_interval > 0
                else f"{posture_zh}  已干预 {interv_count} 次"
            )
            if is_zh
            else (
                f"{posture}  reflect/{refl_interval}  next #{next_refl}"
                if refl_interval > 0
                else f"{posture}  {interv_count} interventions"
            )
        )
        cadence_right = (
            (f"免打扰 {snoozed_count} 席" if is_zh else f"{snoozed_count} snoozed")
            if snoozed_count > 0
            else (
                f"干预 {interv_count}/{len(audit_nodes)}"
                if is_zh
                else f"act {interv_count}/{len(audit_nodes)}"
            )
        )

        team_cards = (
            TeamContextCard(
                column="downstream",
                group_title="Monitored target session",
                title=pulse_title,
                header_left=translate("Frontier & seats", language),
                header_right=f"#{latest_num}" if latest_num > 0 else "",
                status_glyph="●" if exploring_n > 0 else "✓",
                status_text=frontier_status,
                color=COLOR_BLUE,
                click_action=target_click_action,
            ),
            TeamContextCard(
                column="downstream",
                group_title="Monitored target session",
                title=(
                    ", ".join(lease_units[:1])
                    if lease_units
                    else ("实验与硬件队列" if is_zh else "Experiment & lease queue")
                ),
                header_left=translate("Eval pipeline", language),
                header_right=(
                    f"{len(lease_units)} 槽占用"
                    if (is_zh and lease_units)
                    else (f"{len(lease_units)} leased" if lease_units else "")
                ),
                status_glyph="●" if running_ids else ("◷" if queued_ids else "✓"),
                status_text=queue_status,
                color=queue_color,
                item_ids=tuple(running_ids[:2]),
                click_action=target_click_action,
            ),
            TeamContextCard(
                column="downstream",
                group_title="Monitored target session",
                title=(
                    audit_nodes[-1].headline
                    if audit_nodes
                    else ("战略反思与熔断节律" if is_zh else "Reflection & circuit-breaker cadence")
                ),
                header_left=translate("Reflection cadence", language),
                header_right=cadence_right,
                status_glyph="★" if (audit_nodes and audit_nodes[-1].is_reflection) else "●",
                status_text=cadence_status,
                color=COLOR_LAVENDER,
                click_action="detail_tab:watchdog-tab" if audit_nodes else "",
            ),
        )
        return SidecarViewProjection(
            family="watchdog",
            mode="watchdog",
            target_session_directory=target_dir,
            target_session_name=target_name,
            watchdog_nodes=tuple(audit_nodes),
            team_context_cards=team_cards,
        )

    def _parse_standalone_checker_report(
        self,
        report_path: Path,
        *,
        fallback_number: int,
    ) -> tuple[str, int, tuple[_StandaloneNodeVerdict, ...], str]:
        """Parse `## Node #<id> (APPROVED | REJECTED (...))` verdicts from a standalone Checker `.md`."""
        sig = file_stat_signature(report_path)
        if (
            sig is not None
            and (cached := self._chk_report_cache.get(report_path)) is not None
            and cached[0] == sig
        ):
            return (cached[1], cached[2], cached[3], cached[4])

        stem_match = _REPORT_NUMBER_RE.match(report_path.name)
        checker_agent = (stem_match.group(1) or "checker-1") if stem_match else "checker-1"
        review_number = int(stem_match.group(2)) if stem_match else fallback_number
        report_title = f"Verification #{review_number}"
        verdicts: list[_StandaloneNodeVerdict] = []

        with suppress(OSError, UnicodeError):
            lines = report_path.read_text(encoding="utf-8", errors="replace").splitlines()
            current_id: str | None = None
            current_approved = False
            current_reason = ""

            def _flush_current() -> None:
                nonlocal current_id, current_reason
                if current_id is not None:
                    verdicts.append(
                        _StandaloneNodeVerdict(
                            exploration_id=current_id,
                            approved=current_approved,
                            reason=current_reason,
                            checker_agent=checker_agent,
                            review_number=review_number,
                            report_path=report_path,
                        )
                    )
                    current_id = None
                    current_reason = ""

            for raw_line in lines:
                stripped = raw_line.strip()
                if stripped.startswith("# ") and not stripped.startswith("## "):
                    report_title = stripped[2:].strip().replace("`", "")
                    continue
                if h2_m := _CHECKER_NODE_VERDICT_H2_RE.match(stripped):
                    _flush_current()
                    current_id = h2_m.group(1).strip()
                    current_approved = h2_m.group(2).strip().upper().startswith("APPROVED")
                    continue
                if current_id is not None and stripped.startswith("- Verdict reason:"):
                    current_reason = stripped.removeprefix("- Verdict reason:").strip()
            _flush_current()

        packed = tuple(verdicts)
        if sig is not None:
            self._chk_report_cache[report_path] = (
                sig,
                checker_agent,
                review_number,
                packed,
                report_title,
            )
        return (checker_agent, review_number, packed, report_title)

    def _parse_card_links_and_nodes(
        self,
        entry: KnowledgeEntry,
        known_rel_paths: set[str],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Extract Section 8 internal `.md` cross-links and `#ID` references cached by `mtime_ns`."""
        sig = file_stat_signature(entry.path)
        if (
            sig is not None
            and (cached := self._kb_card_cache.get(entry.path)) is not None
            and cached[0] == sig
        ):
            filtered = tuple(
                rel for rel in cached[1] if rel in known_rel_paths and rel != entry.relative_path
            )
            return (filtered, cached[2])

        related_all: list[str] = []
        empirical_ids: list[str] = []
        kb_root = entry.path.parent.parent.resolve()
        with suppress(OSError, UnicodeError, ValueError):
            raw_text = entry.path.read_text(encoding="utf-8")
            _, lead, sections = parse_knowledge_markdown(raw_text, source_label=str(entry.path))
            for heading, body in sections:
                if heading in _RELATED_WORK_HEADINGS:
                    for raw_target in (
                        *(m.group(1) for m in _MARKDOWN_REL_MD_LINK_RE.finditer(body)),
                        *(m.group(1) for m in _INLINE_REL_MD_RE.finditer(body)),
                    ):
                        clean_target = raw_target.split("#", 1)[0].strip()
                        if not clean_target.endswith(".md"):
                            continue
                        candidate = (entry.path.parent / clean_target).resolve()
                        if candidate.is_relative_to(kb_root):
                            rel_posix = candidate.relative_to(kb_root).as_posix()
                            if rel_posix != INDEX_FILENAME and rel_posix not in related_all:
                                related_all.append(rel_posix)
                if heading in _EMPIRICAL_HEADINGS:
                    for m_id in _NODE_ID_TOKEN_RE.finditer(body):
                        nid = m_id.group(1)
                        if nid not in empirical_ids:
                            empirical_ids.append(nid)
            for m_lead in _NODE_ID_TOKEN_RE.finditer(lead):
                nid = m_lead.group(1)
                if nid not in empirical_ids:
                    empirical_ids.append(nid)

        raw_related = tuple(related_all)
        capped_ids = tuple(empirical_ids[:4])
        if sig is not None:
            self._kb_card_cache[entry.path] = (sig, raw_related, capped_ids)
        filtered = tuple(
            rel for rel in raw_related if rel in known_rel_paths and rel != entry.relative_path
        )
        return (filtered, capped_ids)

    def _parse_watchdog_report_node(
        self,
        report_path: Path,
        *,
        fallback_number: int,
        is_intervention: bool,
        reflection_interval: int,
        history_flag: bool | None,
        language: UiLanguage,
    ) -> WatchdogAuditNode:
        """Parse action, strategic reflection milestone, target `#ID`/seats, and headline from `.md`."""
        sig = file_stat_signature(report_path)
        interval_key = -1 if history_flag is not None else reflection_interval
        cache_key = (report_path, is_intervention, history_flag, interval_key, language)
        if (
            sig is not None
            and (cached := self._wd_node_cache.get(cache_key)) is not None
            and cached[0] == sig
        ):
            return cached[1]

        stem_match = _REPORT_NUMBER_RE.match(report_path.name)
        auditor_agent = (stem_match.group(1) or "watchdog-1") if stem_match else "watchdog-1"
        review_number = int(stem_match.group(2)) if stem_match else fallback_number
        action = "queue_steer" if is_intervention else "observe"
        headline = ""
        action_lines: list[str] = []
        principle_lines: list[str] = []
        raw_text_sample = ""

        with suppress(OSError, UnicodeError):
            raw_full = report_path.read_text(encoding="utf-8", errors="replace")
            raw_text_sample = raw_full[:4096]
            lines = raw_full.splitlines()
            if lines and (h1_match := _WATCHDOG_H1_RE.match(lines[0].strip())):
                review_number = int(h1_match.group(1))
                if h1_match.group(2):
                    action = h1_match.group(2).strip().lower()
            in_principles = False
            for raw_line in lines[1:36]:
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("- Inspected primary files:"):
                    if stripped.startswith("- "):
                        in_principles = False
                    continue
                if stripped.startswith("- Applied principles:"):
                    in_principles = True
                    continue
                if stripped.startswith("- Diagnosis:"):
                    in_principles = False
                    diag_body = stripped.removeprefix("- Diagnosis:").strip()
                    diag_clean = _clean_watchdog_headline(diag_body, language=language)
                    if diag_clean and not headline:
                        headline = diag_clean
                    action_lines.append(diag_body)
                    continue
                if stripped.startswith("- "):
                    in_principles = False
                    if not stripped.startswith("- Self & peer check:"):
                        action_lines.append(stripped[2:].strip())
                    continue
                if in_principles and raw_line.startswith(("  -", "  *")):
                    principle_lines.append(stripped.lstrip("-* ").strip())
                elif not headline and not stripped.startswith(("#", "```", "|", "<!--")):
                    action_lines.append(stripped)

        if not headline:
            for cand in (*action_lines, *principle_lines):
                cleaned = _clean_watchdog_headline(cand, language=language)
                if cleaned:
                    headline = cleaned
                    break
        if not headline:
            headline = f"Watchdog #{review_number}"

        scan_corpus = "\n".join((*action_lines[:4], headline))
        target_nodes: list[str] = []
        for m_node in _NODE_ID_TOKEN_RE.finditer(scan_corpus):
            nid = m_node.group(1)
            if nid not in target_nodes:
                target_nodes.append(nid)
        target_seats: list[str] = []
        for m_seat in _SEAT_TOKEN_RE.finditer(scan_corpus):
            seat_tok = m_seat.group(1)
            if seat_tok != auditor_agent and seat_tok not in target_seats:
                target_seats.append(seat_tok)

        if history_flag is not None:
            is_refl = history_flag
        elif _WATCHDOG_REFLECTION_TEXT_RE.search(raw_text_sample):
            is_refl = True
        elif _WATCHDOG_ROUTINE_TEXT_RE.search(raw_text_sample):
            is_refl = False
        else:
            is_refl = reflection_interval > 0 and (review_number % reflection_interval == 0)

        refl_cycle = (
            max(1, review_number // reflection_interval)
            if (is_refl and reflection_interval > 0)
            else (1 if is_refl else None)
        )

        node = WatchdogAuditNode(
            report_path=report_path,
            review_number=review_number,
            auditor_agent=auditor_agent,
            action=action,
            is_intervention=is_intervention or action != "observe",
            is_reflection=is_refl,
            reflection_cycle=refl_cycle,
            headline=headline,
            target_nodes=tuple(target_nodes[:3]),
            target_seats=tuple(target_seats[:2]),
        )
        if sig is not None:
            self._wd_node_cache[cache_key] = (sig, node)
        return node


# ----------------------------------------------------------------------
# Internal target resolution and lightweight metadata parsers
# ----------------------------------------------------------------------


def _resolve_companion_knowledge_agent(target_dir: Path | None) -> str:
    """Resolve the active or most recent `knowledge-*` seat name from an attached knowledge sidecar."""
    if target_dir is None:
        return "knowledge-1"
    kb_sub = target_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / "sidecar-knowledge-live"
    ckpt = read_json_object(
        kb_sub / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
    )
    if isinstance(ckpt, Mapping):
        raw_kn = str(ckpt.get("knowledge_name") or "").strip()
        if raw_kn:
            _, bare_kn = split_member_reference(raw_kn)
            return bare_kn or raw_kn
    states = read_json_object(kb_sub / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json")
    if isinstance(states, Mapping) and isinstance(m_list := states.get("members"), list):
        best_ag = ""
        best_rank = (-1, -1)
        for raw_m in m_list:
            if isinstance(raw_m, Mapping) and str(raw_m.get("workgroup") or "") == "knowledge":
                ag = str(raw_m.get("agent") or "").strip()
                if ag:
                    _, _, gen = parse_member_seat_and_generation(ag)
                    rank = (int(raw_m.get("state") != "retired"), gen)
                    if rank > best_rank:
                        best_rank = rank
                        best_ag = ag
        if best_ag:
            return best_ag
    return "knowledge-1"


def _resolve_sidecar_reference_dirs(
    session_directory: Path,
    raw_ckpt: Mapping[str, Any] | None,
) -> tuple[Path, ...]:
    """Resolve all distinct `--reference` target directories configured on `session_directory`."""
    resolved = session_directory.resolve()
    output_root = resolved.parent
    found: list[Path] = []
    if isinstance(raw_ckpt, Mapping):
        for key in ("target_session", "reference_session"):
            raw_val = raw_ckpt.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                cand = resolve_session_ref_dir(
                    raw_val,
                    session_root=resolved,
                    output_root=output_root,
                )
                if cand is not None and cand.is_dir():
                    r_cand = cand.resolve()
                    if r_cand not in found:
                        found.append(r_cand)

    raw_wf = read_session_workflow_record(resolved)
    if isinstance(raw_wf, Mapping):
        for key in ("references", "reference_sessions"):
            refs = raw_wf.get(key)
            if isinstance(refs, list):
                for entry in refs:
                    raw_ref = (
                        str(entry.get("directory") or entry.get("name") or "")
                        if isinstance(entry, Mapping)
                        else (entry if isinstance(entry, str) else "")
                    )
                    cand = resolve_session_ref_dir(
                        raw_ref,
                        session_root=resolved,
                        output_root=output_root,
                    )
                    if cand is not None and cand.is_dir():
                        r_cand = cand.resolve()
                        if r_cand not in found:
                            found.append(r_cand)
    return tuple(found)


def _resolve_sidecar_target_session_dir(
    session_directory: Path,
    *,
    root_session_directory: Path,
    raw_ckpt: Mapping[str, object] | None,
) -> Path | None:
    """Resolve the primary target session monitored, verified, or curated by `session_directory`."""
    resolved = session_directory.resolve()
    if (enclosing := resolve_enclosing_parent_session_dir(resolved)) is not None:
        return enclosing.resolve()
    if (
        resolved != root_session_directory.resolve()
        and (root_session_directory / "explorations" / "lineage.sqlite3").is_file()
    ):
        return root_session_directory.resolve()
    ref_dirs = _resolve_sidecar_reference_dirs(resolved, raw_ckpt)
    return ref_dirs[0] if ref_dirs else None


def _extract_reference_names(
    session_directory: Path,
    raw_ckpt: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    """Collect distinct `--reference` session names configured on a standalone sidecar run."""
    names: list[str] = []
    if isinstance(raw_ckpt, Mapping):
        raw_t = raw_ckpt.get("target_session")
        if isinstance(raw_t, str) and raw_t.strip():
            names.append(Path(raw_t.strip()).name)
    raw_wf = read_session_workflow_record(session_directory)
    if isinstance(raw_wf, Mapping):
        for key in ("references", "reference_sessions"):
            refs = raw_wf.get(key)
            if isinstance(refs, list):
                for entry in refs:
                    nm = (
                        str(entry.get("name") or Path(str(entry.get("directory") or "")).name)
                        if isinstance(entry, Mapping)
                        else (Path(entry.strip()).name if isinstance(entry, str) else "")
                    )
                    if nm and nm not in names:
                        names.append(nm)
    return tuple(names)


def _read_published_report_names(owner_dir: Path) -> list[str]:
    """Read `watchdog/published.json` entries without creating directories."""
    idx_path = owner_dir / "watchdog" / "published.json"
    if not idx_path.is_file():
        return []
    with suppress(OSError, UnicodeError, ValueError):
        parsed = json.loads(idx_path.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            return [str(x) for x in parsed if isinstance(x, str) and x.endswith(".md")]
    return []


def _read_intervention_report_names(owner_dir: Path) -> list[str]:
    """Read `watchdog/interventions.json` entries without creating directories."""
    idx_path = owner_dir / "watchdog" / "interventions.json"
    if not idx_path.is_file():
        return []
    with suppress(OSError, UnicodeError, ValueError):
        parsed = json.loads(idx_path.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            return [str(x) for x in parsed if isinstance(x, str) and x.endswith(".md")]
    return []


def _read_checker_durations(
    checker_dir: Path,
) -> tuple[dict[str, tuple[str, str, float]], dict[str, int]]:
    """Read `review_durations.jsonl` -> `({item_id: (checker, model, seconds)}, {checker: count})`."""
    path = checker_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "review_durations.jsonl"
    by_item: dict[str, tuple[str, str, float]] = {}
    counts: dict[str, int] = defaultdict(int)
    if not path.is_file():
        return (by_item, counts)
    with suppress(OSError, UnicodeError):
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            with suppress(ValueError, TypeError):
                row = json.loads(stripped)
                if not isinstance(row, Mapping):
                    continue
                _, bare_chk = split_member_reference(str(row.get("checker") or ""))
                chk_name = bare_chk or str(row.get("checker") or "").strip()
                mdl = clean_model_label(str(row.get("model") or ""))
                elapsed = float(row.get("elapsed_seconds") or 0.0)
                cands = row.get("candidates")
                if chk_name:
                    counts[chk_name] += max(1, len(cands) if isinstance(cands, list) else 1)
                if isinstance(cands, list) and cands:
                    per_item_sec = elapsed / len(cands)
                    for cid in cands:
                        if cid is not None and str(cid):
                            by_item[str(cid)] = (chk_name, mdl, per_item_sec)
    return (by_item, counts)


def _resolve_watchdog_reflection_interval(
    policy_session_dir: Path,
    watchdog_session_dir: Path,
    watchdog_ckpt: Mapping[str, Any] | None,
) -> int:
    """Resolve active `watchdog_reflection_interval` (`5` default, `0` when disabled)."""
    if isinstance(watchdog_ckpt, Mapping):
        override = watchdog_ckpt.get("watchdog_reflection_interval_override")
        if isinstance(override, int):
            return max(0, override)
    for owner in (policy_session_dir, watchdog_session_dir):
        parent_ckpt = read_json_object(
            owner / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
        )
        if isinstance(parent_ckpt, Mapping) and isinstance(
            p_override := parent_ckpt.get("watchdog_reflection_interval_override"), int
        ):
            return max(0, p_override)
        task_dir = owner / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
        rev_num = 1
        latest_rev: Path | None = None
        while (cand := task_dir / f"revision_{rev_num}.json").is_file():
            latest_rev = cand
            rev_num += 1
        if latest_rev is not None:
            payload = read_json_object(latest_rev)
            if isinstance(payload, Mapping) and isinstance(
                constraints := payload.get("constraints"), Mapping
            ):
                raw_int = constraints.get("watchdog_reflection_interval")
                if isinstance(raw_int, int):
                    return max(0, raw_int)
    return 5


def _clean_watchdog_headline(raw_line: str, *, language: UiLanguage) -> str:
    """Strip Markdown bold/headings, path noise, and boilerplate prefixes from a Watchdog headline."""
    text = _LEADING_MD_DECORATION_RE.sub("", raw_line.strip())
    text = _BOILERPLATE_PAREN_RE.sub("", text)
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"^[A-Za-z0-9_.-]+\.md:\s*", "", text)
    prefix_map = (
        (
            ("Preempt-steered ", "即时纠偏 "),
            ("Queued step-boundary note for ", "步界指引 "),
            ("Exploration cadence policy updated:", "动态调整合流与探索节律"),
        )
        if language == "zh"
        else (
            ("Queued step-boundary note for ", "Step steer "),
            ("Exploration cadence policy updated:", "Cadence updated"),
        )
    )
    for prefix, replacement in prefix_map:
        if text.startswith(prefix):
            text = replacement + text.removeprefix(prefix)
            break
    text = re.sub(r"(?:/Users|/home|/export|/tmp|[A-Za-z]:\\)[^\s,，；;）)]+", "", text)
    text = " ".join(text.split()).strip(" :：;；,-")
    if len(text) < 4 or text.startswith("{"):
        return ""
    return text


def companion_sidecar_stat_signature(session_directory: Path) -> tuple[object, ...]:
    """Return an `mtime_ns` signature across attached `subworkflows/sidecar-*` state files."""
    sub_root = session_directory.resolve() / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if not sub_root.is_dir():
        return ()
    sigs: list[object] = [
        file_stat_signature(session_directory / KNOWLEDGE_DIR_NAME / INDEX_FILENAME),
        file_stat_signature(session_directory / "watchdog" / "published.json"),
    ]
    with suppress(OSError):
        for sub_dir in sorted(p for p in sub_root.iterdir() if p.is_dir() and not p.is_symlink()):
            if _classify_sidecar_workflow("", sub_dir) is None:
                continue
            rt = sub_dir / WorkflowConfig.RUNTIME_DIR_NAME
            sigs.append(
                (
                    sub_dir.name,
                    file_stat_signature(rt / "agent_states.json"),
                    file_stat_signature(rt / "workflow" / "checkpoint.json"),
                    file_stat_signature(rt / "workflow" / "review_durations.jsonl"),
                )
            )
    return tuple(sigs)


def build_own_sidecar_delivery_bundle(
    session_directory: Path,
    projection: SidecarViewProjection,
) -> CompanionSidecarBundle:
    """Build seat delivery/review counts when viewing a `sidecar-*` session directly."""
    if projection.family == "knowledge":
        return CompanionSidecarBundle(
            workgroup_deliveries=(("knowledge", len(projection.knowledge_nodes)),),
        )
    if projection.family == "checker":
        _, counts = _read_checker_durations(session_directory)
        by_chk: dict[str, int] = defaultdict(int)
        for node in projection.checker_nodes:
            if node.checker_agent and node.verdict in ("adopted", "stepping_stone", "rejected"):
                by_chk[node.checker_agent] += 1
        for ag, cnt in counts.items():
            by_chk[ag] = max(by_chk[ag], cnt)
        return CompanionSidecarBundle(
            checker_reviews_by_agent=tuple(by_chk.items()),
        )
    return CompanionSidecarBundle(
        workgroup_deliveries=(("watchdogs", len(projection.watchdog_nodes)),),
    )
