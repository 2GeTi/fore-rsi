# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only handoff section assembly over `Task`, `ExplorationPool`, and session ledgers.

Preserves complete active task goals, stop conditions, non-superseded operator directives across
all revisions of `operator_intent.md`, decision-ledger rationales, and falsified dead-end causes
without arbitrary mid-sentence character chopping.
"""

from __future__ import annotations

import sqlite3
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.turn1_briefing import HandoffSection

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
    """Assemble full task directives, decision ledger entries, and pool history for non-blind roles."""
    if agent.role_name == "Checker":
        return ()
    sections: list[HandoffSection] = []
    directive_lines: list[str] = []
    if (current_rev := workflow.task.current_task) is not None:
        full_goal = " ".join(current_rev.task_submission.goal.split())
        directive_lines.append(
            f"- Task r{current_rev.revision_number} "
            f"(`{current_rev.revision_file_path.resolve()}`): {full_goal}"
        )
        stops = current_rev.task_submission.constraints.stop_conditions
        if stops:
            joined_stops = "; ".join(
                " ".join(str(cond).split()) for cond in stops if str(cond).strip()
            )
            if joined_stops:
                directive_lines.append(f"- Stop conditions: {joined_stops}")
        comments = current_rev.task_submission.task_comments
        if comments:
            for comment in comments:
                cleaned_comment = " ".join(str(comment).split())
                if cleaned_comment:
                    directive_lines.append(f"- Task comment: {cleaned_comment}")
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
        for item in mature_items[-6:]:
            adopted = (
                ", ".join(item.adopted_conditions)
                if item.adopted_conditions
                else "stepping-stone/base"
            )
            clean_name = " ".join(item.name.split())
            history_lines.append(
                f"- Mature #{item.exploration_id} {clean_name} (adopted: {adopted})"
            )
        retired_items = [
            item
            for item in pool_items
            if item.exploration_id
            and item.status == "retired"
            and item.exploration_id not in covered_ids
        ]
        for item in retired_items[-6:]:
            why = " ".join(
                (
                    item.branch_stop_reason
                    or item.analysis_summary
                    or item.experiment_summary
                    or "retired"
                ).split()
            )
            clean_name = " ".join(item.name.split())
            history_lines.append(f"- Retired #{item.exploration_id} {clean_name}: {why}")
    if history_lines:
        sections.append(("Frontier & Rejected Paths", tuple(history_lines)))
    return tuple(sections)


def extract_recent_operator_intent_lines(intent_path: Path) -> list[str]:
    """Return all distinct active directive bullets across every revision in `operator_intent.md`."""
    if not intent_path.is_file():
        return []
    with suppress(OSError):
        raw = intent_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return []
        if "\n## [" not in f"\n{raw}":
            plain = [
                " ".join(line.lstrip("-* ").split())
                for line in raw.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            deduped_plain = list(dict.fromkeys(entry for entry in plain if entry))
            return [f"- Operator intent: {entry}" for entry in deduped_plain]

        chunks = [part.strip() for part in f"\n{raw}".split("\n## [")[1:] if part.strip()]
        bullets: list[str] = []
        seen_norms: set[str] = set()
        for chunk in chunks:
            header_line = chunk.splitlines()[0].strip()
            rev_tag = f"[{header_line}" if not header_line.startswith("[") else header_line
            subsections = [sub.strip() for sub in f"\n{chunk}".split("\n### ")[1:] if sub.strip()]
            chosen_lines: list[str] = []
            for sub in subsections:
                _, _, sub_rest = sub.partition("\n")
                for line in sub_rest.splitlines():
                    cleaned = " ".join(line.lstrip("-* ").split())
                    if (
                        not cleaned
                        or cleaned.startswith("#")
                        or cleaned.endswith("`task_comments`:")
                    ):
                        continue
                    norm = cleaned.lower()
                    if norm not in seen_norms:
                        seen_norms.add(norm)
                        chosen_lines.append(cleaned)
            if not chosen_lines:
                for line in chunk.splitlines()[1:]:
                    cleaned = " ".join(line.lstrip("-* ").split())
                    if cleaned and not cleaned.startswith("#"):
                        norm = cleaned.lower()
                        if norm not in seen_norms:
                            seen_norms.add(norm)
                            chosen_lines.append(cleaned)
            if chosen_lines:
                bullets.append(f"- Operator directive {rev_tag}: {' | '.join(chosen_lines)}")
        return bullets
    return []


def extract_recent_decision_ledger_lines(
    ledger_path: Path,
    *,
    max_entries: int = 8,
) -> tuple[list[str], set[str]]:
    """Return `(summary_lines, covered_candidate_ids)` from tail entries of `decision_ledger.md`."""
    lines: list[str] = []
    covered_ids: set[str] = set()
    if not ledger_path.is_file():
        return lines, covered_ids
    with suppress(OSError):
        raw = ledger_path.read_text(encoding="utf-8", errors="replace")
        entries = [part.strip() for part in f"\n{raw}".split("\n## #")[1:] if part.strip()]
        for entry in entries[-max_entries:]:
            entry_lines = [row.strip() for row in entry.splitlines() if row.strip()]
            if not entry_lines:
                continue
            head = " ".join(entry_lines[0].split())
            cand_token = head.split()[0].strip()
            if cand_token:
                covered_ids.add(cand_token)
            details = [
                " ".join(row.lstrip("- ").split())
                for row in entry_lines[1:5]
                if row.startswith("- ")
            ]
            joined = f": {' | '.join(details)}" if details else ""
            lines.append(f"- #{head}{joined}")
    return lines, covered_ids
