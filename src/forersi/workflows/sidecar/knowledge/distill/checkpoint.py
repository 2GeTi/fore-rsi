# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Checkpoint schema for `sidecar-knowledge-distill`."""

from __future__ import annotations

from pydantic import Field

from ..agents import KnowledgeCheckpointBase

__all__ = ["SidecarKnowledgeDistillCheckpoint"]


class SidecarKnowledgeDistillCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    distilled_session_dirs: list[str] = Field(default_factory=list)
