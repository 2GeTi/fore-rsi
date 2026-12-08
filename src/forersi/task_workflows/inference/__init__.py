# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `inference` RSI workflow for model-, chip-, and cluster-specialized inference code."""

from pathlib import Path
from typing import TYPE_CHECKING

PROMPTS_DIR = Path(__file__).with_name("prompts")
KNOWLEDGE_BASE_DIR = Path(__file__).with_name("knowledge_base")

if TYPE_CHECKING:
    from .workflow import InferenceWorkflow

__all__ = [
    "KNOWLEDGE_BASE_DIR",
    "PROMPTS_DIR",
    "InferenceWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve `InferenceWorkflow` lazily without circular imports from role or prompt helpers."""
    if name == "InferenceWorkflow":
        from .workflow import InferenceWorkflow

        globals()[name] = InferenceWorkflow
        return InferenceWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
