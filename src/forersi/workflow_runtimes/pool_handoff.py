# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only handoff section assembly over `Task`, `ExplorationPool`, and `operator_intent.md`.

Preserves complete active task goals, stop conditions, non-superseded operator directives across
all revisions of `operator_intent.md`, promoted mature milestones, and falsified dead-end causes
directly from `ExplorationPool` without duplicate side ledgers or mid-sentence character chopping.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.turn1_briefing import DeadEndAutopsy, HandoffSection
from forersi.workflow_runtimes.types import BASELINE_ID

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "build_task_pool_handoff_sections",
    "collect_recent_dead_end_autopsies",
    "extract_recent_operator_intent_lines",
]


def build_task_pool_handoff_sections(
    workflow: TaskPoolWorkflow,
    agent: BaseAgent,
    *,
    intent_path: Path,
) -> tuple[HandoffSection, ...]:
    """Assemble full task directives and `ExplorationPool` frontier/dead-end history for non-blind roles."""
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
        sections.append(("Task Requirements & Notes", tuple(directive_lines)))

    history_lines: list[str] = []
    with suppress(OSError, sqlite3.Error, ValueError):
        pool_items = workflow.exploration_pool.list()
        mature_items = [
            item for item in pool_items if item.exploration_id and item.status == "mature"
        ]
        for item in mature_items[-8:]:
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
            item for item in pool_items if item.exploration_id and item.status == "retired"
        ]
        for item in retired_items[-8:]:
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
            session_dir / WorkflowConfig.RUNTIME_DIR_NAME / ".operator-intent-revision.json"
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
                f"- Task requirements (`{resolved}`, {rev_clause}"
                f"sha256=`{digest}`, {len(raw_bytes):,} bytes{entries_clause}): "
                "delivered in full on Turn 1 and re-injected automatically after any context "
                "compaction, rotation, reset, or task update; re-open on disk anytime you want "
                "to check exact wording."
            )
        ]
    return []


def _normalize_candidate_title(title: str) -> str:
    """Normalize a candidate title for `(candidate_id, title)` deduplication."""
    return " ".join(title.split()).lower()


def _sanitize_autopsy_field(text: str, *, max_chars: int | None = None) -> str:
    """Normalize single-line autopsy prose and strip triple-backtick fences forbidden in briefings."""
    cleaned = " ".join(text.replace("```", "`").split())
    if max_chars is not None and len(cleaned) > max_chars:
        return cleaned[:max_chars]
    return cleaned


def collect_recent_dead_end_autopsies(
    pool_items: Sequence[ExplorationItem],
    *,
    max_entries: int = 6,
    latest_autopsy: DeadEndAutopsy | None = None,
    latest_candidate_key: tuple[str, str] | None = None,
    patch_path_resolver: Callable[[ExplorationItem], Path | None] | None = None,
) -> tuple[DeadEndAutopsy, ...]:
    """Collect deduplicated recent `DeadEndAutopsy` entries directly from `ExplorationPool`."""
    dead_ends: list[DeadEndAutopsy] = []
    seen_keys: set[tuple[str, str]] = set()
    if latest_autopsy is not None:
        dead_ends.append(latest_autopsy)
        if latest_candidate_key is not None:
            seen_keys.add(
                (latest_candidate_key[0], _normalize_candidate_title(latest_candidate_key[1]))
            )

    for settled_item in reversed(pool_items):
        if len(dead_ends) >= max_entries:
            break
        if (
            settled_item.exploration_id
            and settled_item.exploration_id != BASELINE_ID
            and settled_item.status == "retired"
            and settled_item.branch_stop_reason
        ):
            key = (settled_item.exploration_id, _normalize_candidate_title(settled_item.name))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            route = _sanitize_autopsy_field(f"#{settled_item.exploration_id} ({settled_item.name})")
            if any(existing.attempted_route == route for existing in dead_ends):
                continue
            patch_file = (
                patch_path_resolver(settled_item) if patch_path_resolver is not None else None
            )
            falsification = (
                _sanitize_autopsy_field(settled_item.branch_stop_reason, max_chars=400) or route
            )
            dead_ends.append(
                DeadEndAutopsy(
                    attempted_route=route,
                    physical_falsification=falsification,
                    archived_patch_path=(
                        str(patch_file) if patch_file is not None and patch_file.is_file() else None
                    ),
                )
            )
    return tuple(dead_ends)
