# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge` workflow for community SOTA curation and formal knowledge promotion."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflow import SidecarKnowledgeWorkflow

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

__all__ = [
    "PROMPTS_DIR",
    "SidecarKnowledgeWorkflow",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `SidecarKnowledgeWorkflow` to avoid circular imports."""
    if name == "SidecarKnowledgeWorkflow":
        from .workflow import SidecarKnowledgeWorkflow

        return SidecarKnowledgeWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
