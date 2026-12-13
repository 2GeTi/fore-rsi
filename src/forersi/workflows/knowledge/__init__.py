# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `knowledge` workflow for offline community SOTA curation and formal knowledge promotion."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflow import KnowledgeWorkflow

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

__all__ = [
    "PROMPTS_DIR",
    "KnowledgeWorkflow",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `KnowledgeWorkflow` to avoid circular imports."""
    if name == "KnowledgeWorkflow":
        from .workflow import KnowledgeWorkflow

        return KnowledgeWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
