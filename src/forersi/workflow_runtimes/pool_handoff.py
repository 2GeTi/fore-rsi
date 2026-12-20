# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only handoff section assembly over `Task`, `ExplorationPool`, and session ledgers."""

from __future__ import annotations

import sqlite3
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.context_handoff import HandoffSection

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "build_task_pool_handoff_sections",
    "extract_recent_decision_ledger_lines",
    "extract_recent_operator_intent_lines",
]


def build_task_pool_handoff_sections(
    workflow: TaskPoolWorkflow,
    agent: BaseAgent,
    *,
    intent_path: Path,
    ledger_path: Path,
) -> tuple[HandoffSection, ...]:
    """Assemble task directives, decision ledger entries, and pool history for non-blind roles."""
    if agent.role_name == "Checker":
        return ()
    sections: list[HandoffSection] = []
    directive_lines: list[str] = []
    if (current_rev := workflow.task.current_task) is not None:
        compact_goal = " ".join(current_rev.task_submission.goal.split())[:220]
        directive_lines.append(
            f"- Task r{current_rev.revision_number} "
            f"(`{current_rev.revision_file_path.resolve()}`): {compact_goal}"
        )
        stops = current_rev.task_submission.constraints.stop_conditions
        if stops:
            joined_stops = "; ".join(" ".join(str(cond).split())[:90] for cond in stops[:4])
            directive_lines.append(f"- Stop conditions: {joined_stops}")
    directive_lines.extend(extract_recent_operator_intent_lines(intent_path))
    if directive_lines:
        sections.append(("Task & Operator Directives", tuple(directive_lines)))

    history_lines, covered_ids = extract_recent_decision_ledger_lines(ledger_path)
    with suppress(OSError, sqlite3.Error, ValueError):
        pool_items = workflow.exploration_pool.list()
        mature_items = [
            item
            for item in pool_items
            if item.exploration_id
            and item.status == "mature"
            and item.exploration_id not in covered_ids
        ]
        for item in mature_items[-4:]:
            adopted = (
                ", ".join(item.adopted_conditions)
                if item.adopted_conditions
                else "stepping-stone/base"
            )
            history_lines.append(
                f"- Mature #{item.exploration_id} "
                f"{' '.join(item.name.split())[:80]} (adopted: {adopted})"
            )
        retired_items = [
            item
            for item in pool_items
            if item.exploration_id
            and item.status == "retired"
            and item.exploration_id not in covered_ids
        ]
        for item in retired_items[-5:]:
            why = " ".join(
                (
                    item.branch_stop_reason
                    or item.analysis_summary
                    or item.experiment_summary
                    or "retired"
                ).split()
            )[:160]
            history_lines.append(
                f"- Retired #{item.exploration_id} {' '.join(item.name.split())[:70]}: {why}"
            )
    if history_lines:
        sections.append(("Frontier & Rejected Paths", tuple(history_lines)))
    return tuple(sections)


def extract_recent_operator_intent_lines(intent_path: Path, *, max_entries: int = 2) -> list[str]:
    """Return compact tail directive bullets extracted structurally from `operator_intent.md`."""
    if not intent_path.is_file():
        return []
    with suppress(OSError):
        raw = intent_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        if "\n## [" not in f"\n{raw}":
            plain = [
                " ".join(line.lstrip("-* ").split())[:180]
                for line in raw.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            return [f"- Operator intent: {entry}" for entry in plain[-3:] if entry]
        chunks = [part.strip() for part in f"\n{raw}".split("\n## [")[1:] if part.strip()]
        bullets: list[str] = []
        for chunk in chunks[-max_entries:]:
            subsections = [sub.strip() for sub in f"\n{chunk}".split("\n### ")[1:] if sub.strip()]
            chosen_lines: list[str] = []
            active_subs = subsections[:2] if len(subsections) >= 3 else subsections[:1]
            for sub in active_subs:
                _, _, sub_rest = sub.partition("\n")
                sub_items = [
                    cleaned
                    for line in sub_rest.splitlines()
                    if (cleaned := " ".join(line.lstrip("-* ").split()))
                    and not cleaned.startswith("#")
                    and not cleaned.endswith("`task_comments`:")
                ]
                if sub_items:
                    chosen_lines.append("; ".join(sub_items)[:150])
            if not chosen_lines:
                chosen_lines = [
                    " ".join(line.lstrip("-* ").split())
                    for line in chunk.splitlines()[1:]
                    if line.strip() and not line.lstrip().startswith("#")
                ][:2]
            if chosen_lines:
                bullets.append(f"- Operator directive: {' | '.join(chosen_lines)[:200]}")
        return bullets
    return []


def extract_recent_decision_ledger_lines(
    ledger_path: Path, *, max_entries: int = 5
) -> tuple[list[str], set[str]]:
    """Return `(summary_lines, covered_candidate_ids)` from tail entries of `decision_ledger.md`."""
    lines: list[str] = []
    covered_ids: set[str] = set()
    if not ledger_path.is_file():
        return lines, covered_ids
    with suppress(OSError):
        raw = ledger_path.read_text(encoding="utf-8")
        entries = [part.strip() for part in f"\n{raw}".split("\n## #")[1:] if part.strip()]
        for entry in entries[-max_entries:]:
            entry_lines = [row.strip() for row in entry.splitlines() if row.strip()]
            if not entry_lines:
                continue
            head = entry_lines[0]
            cand_token = head.split()[0].strip()
            if cand_token:
                covered_ids.add(cand_token)
            details = [
                " ".join(row.lstrip("- ").split())[:150]
                for row in entry_lines[1:3]
                if row.startswith("- ")
            ]
            joined = f": {' | '.join(details)}" if details else ""
            lines.append(f"- #{head[:110]}{joined}")
    return lines, covered_ids
