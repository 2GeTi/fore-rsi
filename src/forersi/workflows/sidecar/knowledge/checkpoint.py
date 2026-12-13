# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `KnowledgeCheckpoint` persistence for `SidecarKnowledgeWorkflow` (`Coordinator`, `Curator`, `Checker`)."""

from __future__ import annotations

from pathlib import Path

from forersi.workflow_runtimes.lead_checker_workflow import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
    load_pool_checkpoint,
    pool_checkpoint_path,
    save_pool_checkpoint,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "CURATORS_WORKGROUP_NAME",
    "KnowledgeCheckpoint",
    "knowledge_checkpoint_path",
    "load_knowledge_checkpoint",
    "save_knowledge_checkpoint",
]

CURATORS_WORKGROUP_NAME = "curators"


class KnowledgeCheckpoint(LeadCheckerCheckpoint):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    curator_name: str | None = None
    active_candidate_id: str | None = None
    sync_target_dir: str | None = None


def knowledge_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return pool_checkpoint_path(session_directory)


def load_knowledge_checkpoint(session_directory: Path) -> KnowledgeCheckpoint:
    """Read `KnowledgeCheckpoint` from disk, returning an empty checkpoint if absent."""
    return load_pool_checkpoint(session_directory, KnowledgeCheckpoint)


def save_knowledge_checkpoint(
    session_directory: Path,
    checkpoint: KnowledgeCheckpoint,
) -> None:
    """Atomically write `KnowledgeCheckpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    save_pool_checkpoint(session_directory, checkpoint)
