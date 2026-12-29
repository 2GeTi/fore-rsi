# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stateless read-only sidecar metadata readers, Markdown parsers, and companion pool aggregators.

Owns pure disk-inspection helpers shared by `session/snapshot.py` and `SidecarGraphPollCache`
with zero mutable caches and zero Textual dependencies:
- Target and `--reference` session path resolution plus scoped `sidecar-checker` knowledge fallback.
- Read-only `WatchdogReports` index, `review_durations.jsonl`, and `watchdog_reflection_interval`
  metadata readers reusing `WatchdogReports` and `read_latest_task_revision`.
- Markdown parsers for 9-section knowledge card cross-links, standalone `sidecar-checker` verdict
  headings, and Watchdog audit/reflection reports.
- Parent-session `subworkflows/sidecar-*` companion aggregation and delivery counters.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forersi.agent_runtimes.pane_state import (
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
from forersi.reporting import BASELINE_ID
from forersi.sessions.location import read_session_workflow_record
from forersi.ui.tui.work_progress.graphs.sidecar_models import (
    REPORT_NUMBER_RE,
    CompanionSidecarBundle,
    SidecarViewProjection,
    WatchdogAuditNode,
    classify_sidecar_workflow,
    extract_watchdog_review_number,
)
from forersi.ui.tui.work_progress.i18n import clean_model_label
from forersi.ui.tui.work_progress.session.subworkflows import (
    file_stat_signature,
    read_json_object,
    resolve_session_ref_dir,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_latest_task_revision,
    read_task_stop,
)
from forersi.workflow_runtimes.handoffs.roster import (
    read_saved_role_quota_caps,
    reconcile_checkpoint_seat_rosters,
)
from forersi.workflow_runtimes.knowledge.markdown import parse_knowledge_markdown
from forersi.workflow_runtimes.knowledge.store import (
    INDEX_FILENAME,
    KNOWLEDGE_DIR_NAME,
    KnowledgeEntry,
    KnowledgeStore,
    resolve_session_knowledge_directory,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.runtime.subworkflows import resolve_enclosing_parent_session_dir

__all__ = [
    "StandaloneNodeVerdict",
    "build_own_sidecar_delivery_bundle",
    "companion_sidecar_stat_signature",
    "extract_reference_names",
    "parse_card_links_and_nodes",
    "parse_standalone_checker_report",
    "parse_watchdog_report_node",
    "read_checker_durations",
    "read_companion_sidecar_bundle",
    "read_watchdog_index_names",
    "resolve_companion_knowledge_agent",
    "resolve_sidecar_reference_dirs",
    "resolve_sidecar_target_session_dir",
    "resolve_viewer_knowledge_directory",
    "resolve_watchdog_reflection_interval",
]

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
class StandaloneNodeVerdict:
    """Parsed per-node blind verification outcome from a standalone `sidecar-checker` report."""

    exploration_id: str
    approved: bool
    reason: str
    checker_agent: str
    review_number: int
    report_path: Path


# ----------------------------------------------------------------------
# Companion sidecar aggregation & viewer knowledge resolution
# ----------------------------------------------------------------------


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
    classified = classify_sidecar_workflow("", session_directory)
    if classified is not None and classified[0] == "checker":
        target_dir = resolve_sidecar_target_session_dir(
            session_directory,
            root_session_directory=root_session_directory or session_directory,
            raw_ckpt=raw_checkpoint,
        )
        if target_dir is not None:
            borrowed = (target_dir / KNOWLEDGE_DIR_NAME).resolve()
            if (borrowed / INDEX_FILENAME).is_file():
                return borrowed
    return own_or_curated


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
            if classify_sidecar_workflow("", sub_dir) is None:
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
        classified = classify_sidecar_workflow("", sub_dir)
        if classified is None:
            continue
        family, _ = classified
        sub_name = sub_dir.name
        ckpt = read_json_object(
            sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
        )
        states = read_json_object(
            sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        )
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
            pub_list = read_watchdog_index_names(session_directory)
            latest_rev = int(ckpt.get("review_number") or 0) if isinstance(ckpt, Mapping) else 0
            if pub_list:
                last_num = extract_watchdog_review_number(
                    Path(pub_list[-1]), fallback=len(pub_list)
                )
                latest_rev = max(latest_rev, last_num)
            interval = resolve_watchdog_reflection_interval(session_directory, sub_dir, ckpt)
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
            processed_ids: list[object] = (
                raw_proc
                if isinstance(ckpt, Mapping)
                and isinstance(raw_proc := ckpt.get("processed_node_ids"), list)
                else []
            )
            settled_candidates = sum(
                1
                for it in items
                if it.exploration_id
                and it.exploration_id != BASELINE_ID
                and it.status in ("mature", "retired", "rejected")
            )
            deliveries["knowledge"] = card_count
            if settled_candidates > 0:
                done_n = min(settled_candidates, len(processed_ids))
                notes["knowledge"] = (
                    f"已归档 {done_n}/{settled_candidates}"
                    if is_zh
                    else f"{done_n}/{settled_candidates} archived"
                )
            elif card_count > 0:
                notes["knowledge"] = f"已成卡 {card_count} 篇" if is_zh else f"{card_count} cards"
        elif family == "checker":
            _, counts = read_checker_durations(sub_dir)
            for chk_ag, count in counts.items():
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
        _, counts = read_checker_durations(session_directory)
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


# ----------------------------------------------------------------------
# Stateless Markdown & report parsers
# ----------------------------------------------------------------------


def parse_card_links_and_nodes(
    entry: KnowledgeEntry,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract Section 8 internal `.md` cross-links and up to 4 `#ID` references from `entry`."""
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
    return (tuple(related_all), tuple(empirical_ids[:4]))


def parse_standalone_checker_report(
    report_path: Path,
    *,
    fallback_number: int,
) -> tuple[str, int, tuple[StandaloneNodeVerdict, ...], str]:
    """Parse `## Node #<id> (APPROVED | REJECTED (...))` verdicts from a standalone Checker `.md`."""
    stem_match = REPORT_NUMBER_RE.match(report_path.name)
    checker_agent = (stem_match.group(1) or "checker-1") if stem_match else "checker-1"
    review_number = int(stem_match.group(2)) if stem_match else fallback_number
    report_title = f"Verification #{review_number}"
    verdicts: list[StandaloneNodeVerdict] = []

    with suppress(OSError, UnicodeError):
        lines = report_path.read_text(encoding="utf-8", errors="replace").splitlines()
        current_id: str | None = None
        current_approved = False
        current_reason = ""

        def _flush_current() -> None:
            nonlocal current_id, current_reason
            if current_id is not None:
                verdicts.append(
                    StandaloneNodeVerdict(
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

    return (checker_agent, review_number, tuple(verdicts), report_title)


def parse_watchdog_report_node(
    report_path: Path,
    *,
    fallback_number: int,
    is_intervention: bool,
    reflection_interval: int,
    history_flag: bool | None,
    language: UiLanguage,
) -> WatchdogAuditNode:
    """Parse action, strategic reflection milestone, target `#ID`/seats, and headline from `.md`."""
    stem_match = REPORT_NUMBER_RE.match(report_path.name)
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

    return WatchdogAuditNode(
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


# ----------------------------------------------------------------------
# Target resolution and read-only session metadata helpers
# ----------------------------------------------------------------------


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


def resolve_companion_knowledge_agent(target_dir: Path | None) -> str:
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


def resolve_sidecar_reference_dirs(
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


def resolve_sidecar_target_session_dir(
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
    ref_dirs = resolve_sidecar_reference_dirs(resolved, raw_ckpt)
    return ref_dirs[0] if ref_dirs else None


def extract_reference_names(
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


def read_watchdog_index_names(
    owner_dir: Path,
    *,
    interventions: bool = False,
) -> list[str]:
    """Read `watchdog/published.json` or `interventions.json` via `WatchdogReports` without creating dirs."""
    store = WatchdogReports(owner_dir)
    with suppress(OSError, UnicodeError, ValueError):
        raw_names = store.intervention_names() if interventions else store.published_names()
        return [name for name in raw_names if name.endswith(".md")]
    return []


def read_checker_durations(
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


def resolve_watchdog_reflection_interval(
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
        payload = read_latest_task_revision(owner)
        if isinstance(payload, Mapping) and isinstance(
            constraints := payload.get("constraints"), Mapping
        ):
            raw_int = constraints.get("watchdog_reflection_interval")
            if isinstance(raw_int, int):
                return max(0, raw_int)
    return 5
