# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Compatibility façade delegating legacy `frontier_brief` callers to `exploration_map`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from forersi.agent_runtimes.usage.summary import SessionUsageSummary
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.evaluation.metrics import FRONTIER_BRIEF_FILENAME
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.knowledge.store import KnowledgeStore

from .exploration_map import (
    EXPLORATION_MAP_FILENAME,
    MAX_EXPLORATION_MAP_BYTES,
    MapBudgetProfile,
    write_exploration_map,
)

__all__ = [
    "EXPLORATION_MAP_FILENAME",
    "FRONTIER_BRIEF_FILENAME",
    "MAX_FRONTIER_BRIEF_BYTES",
    "BriefBudgetProfile",
    "write_exploration_map",
    "write_frontier_brief",
]

MAX_FRONTIER_BRIEF_BYTES = MAX_EXPLORATION_MAP_BYTES
BriefBudgetProfile = MapBudgetProfile


def write_frontier_brief(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    knowledge_store: KnowledgeStore | None = None,
) -> Path:
    """Publish canonical `explorations/exploration_map.md` and mirror legacy `frontier_brief.md`."""
    map_path = write_exploration_map(
        pool,
        goal,
        outcome=outcome,
        items=items,
        usage=usage,
        knowledge_store=knowledge_store,
        filename=EXPLORATION_MAP_FILENAME,
    )
    if FRONTIER_BRIEF_FILENAME == EXPLORATION_MAP_FILENAME:
        return map_path
    legacy_path = pool.directory / FRONTIER_BRIEF_FILENAME
    write_private_text(legacy_path, map_path.read_text(encoding="utf-8"))
    return legacy_path
