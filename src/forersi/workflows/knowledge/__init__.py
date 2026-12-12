# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `knowledge` workflow for offline community SOTA curation and formal knowledge promotion."""

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

from .workflow import KnowledgeWorkflow

__all__ = [
    "PROMPTS_DIR",
    "KnowledgeWorkflow",
]
