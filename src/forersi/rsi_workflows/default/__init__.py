# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Layer-2 general-purpose RSI workflow (`rsi-default`) package."""

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME

if TYPE_CHECKING:
    from .workflow import DefaultRsiWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()
KNOWLEDGE_BASE_DIR = (PACKAGE_DIR / KNOWLEDGE_BASE_DIR_NAME).resolve()

__all__ = [
    "KNOWLEDGE_BASE_DIR",
    "PACKAGE_DIR",
    "PROMPTS_DIR",
    "DefaultRsiWorkflow",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `DefaultRsiWorkflow` to avoid circular imports."""
    if name == "DefaultRsiWorkflow":
        from .workflow import DefaultRsiWorkflow

        return DefaultRsiWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
