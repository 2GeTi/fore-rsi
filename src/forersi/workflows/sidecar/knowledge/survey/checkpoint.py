# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Checkpoint schema for `sidecar-knowledge-survey`."""

from __future__ import annotations

from pydantic import Field

from ..agents import KnowledgeCheckpointBase

__all__ = ["SidecarKnowledgeSurveyCheckpoint"]


class SidecarKnowledgeSurveyCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    screening_completed: bool = False
    screened_topics: list[str] = Field(default_factory=list)
    cached_repos: list[str] = Field(default_factory=list)
    cached_literature: list[str] = Field(default_factory=list)
    credibility_and_probe_plan: str = ""
