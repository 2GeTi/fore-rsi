# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Checkpoint schema for `sidecar-knowledge-live` empirical watermarks and bounded scouting."""

from __future__ import annotations

from pydantic import Field

from ..agents import KnowledgeCheckpointBase

__all__ = ["SidecarKnowledgeLiveCheckpoint"]


class SidecarKnowledgeLiveCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    processed_node_ids: list[str] = Field(default_factory=list)
    scouted_trigger_signatures: list[str] = Field(default_factory=list)
    pending_scout_focuses: list[str] = Field(default_factory=list)
    failed_node_attempts: dict[str, int] = Field(default_factory=dict)
