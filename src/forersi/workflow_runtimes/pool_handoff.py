# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only handoff section assembly over `Task`, `ExplorationPool`, and session ledgers.

Preserves complete active task goals, stop conditions, non-superseded operator directives across
all revisions of `operator_intent.md`, decision-ledger rationales, and falsified dead-end causes
without arbitrary mid-sentence character chopping.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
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
        intent_exists = intent_path.is_file()
        if intent_exists:
            directive_lines.append(
                f"- Active task revision: r{current_rev.revision_number} "
                f"(`{current_rev.revision_file_path.resolve()}`)"
            )
        else:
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
        if comments and not intent_exists:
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
    """Return a single-owner pointer and revision index for `operator_intent.md` without inline duplication."""
    if not intent_path.is_file():
        return []
    with suppress(OSError):
        resolved = intent_path.resolve()
        raw_bytes = resolved.read_bytes()
        if not raw_bytes:
            return []
        raw = raw_bytes.decode("utf-8", errors="replace").strip()
        if not raw:
            return []
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        session_dir = resolved.parents[1] if len(resolved.parents) >= 2 else resolved.parent
        state_path = (
            session_dir
            / WorkflowConfig.RUNTIME_DIR_NAME
            / ".operator-intent-revision.json"
        )
        revision = 0
        if state_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
                payload = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and isinstance(payload.get("revision"), int):
                    revision = max(0, int(payload["revision"]))
        rev_clause = f"revision={revision}, " if revision > 0 else ""
        headings = [
            " ".join(line.strip()[3:].split())
            for line in raw.splitlines()
            if line.strip().startswith("## [")
        ]
        entries_clause = (
            f"; entries: {', '.join(f'`{h}`' for h in headings[-4:])}" if headings else ""
        )
        return [
            (
                f"- Authoritative operator charter (`{resolved}`, {rev_clause}"
                f"sha256=`{digest}`, {len(raw_bytes):,} bytes{entries_clause}): "
                f"open and read `{resolved}` in full on Turn 1 and after any compaction or "
                "charter revision so the user's complete verbatim task, motivation, and "
                "expanded acceptance checks guide your judgment, and state them aloud in full."
            )
        ]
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
