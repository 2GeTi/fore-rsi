# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure stdlib domain models and workflow classifiers for `sidecar-*` graphs and companion pools.

Leaf data contract shared across `dag_layout.py`, `team_layout.py`, `exploration_card_projection.py`,
`sidecar_parsers.py`, `sidecar_graphs.py`, `sidecar_graph_layout.py`, `session/`, `panels/`, and
`app.py` with zero Textual, Rich, SQLite, or runtime-storage dependencies on import.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from forersi.reporting import ComparisonKey, MeasuredBaseline
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem
    from forersi.workflow_runtimes.knowledge.store import KnowledgeEntry

__all__ = [
    "REPORT_NUMBER_RE",
    "CheckerVerdictKind",
    "CheckerVerdictNode",
    "CompanionSidecarBundle",
    "KnowledgeCardNode",
    "SidecarFamily",
    "SidecarViewProjection",
    "TeamContextCard",
    "WatchdogAuditNode",
    "classify_sidecar_workflow",
    "extract_watchdog_review_number",
]

type SidecarFamily = Literal["knowledge", "checker", "watchdog"]
type CheckerVerdictKind = Literal[
    "adopted",
    "stepping_stone",
    "rejected",
    "reviewing",
    "knowledge_verified",
]

REPORT_NUMBER_RE = re.compile(r"^(?:(.+)-)?review-(\d+)\.md$")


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
    verdict: CheckerVerdictKind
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
class SidecarViewProjection:
    """Immutable graph & lower-detail context polled off-thread when viewing a `sidecar-*` session."""

    family: SidecarFamily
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


def classify_sidecar_workflow(
    workflow_name: str,
    session_directory: Path,
) -> tuple[SidecarFamily, str] | None:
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


def extract_watchdog_review_number(report_path: Path, *, fallback: int = 1) -> int:
    """Extract the real published `#review_number` from `<agent>-review-<N>.md` in O(1)."""
    if match := REPORT_NUMBER_RE.match(report_path.name):
        return int(match.group(2))
    return fallback
