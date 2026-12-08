# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Layer-2 general-purpose meta-workflow (`meta-default`) package."""

from pathlib import Path
from typing import TYPE_CHECKING

from .preflight import preflight_workflow_directory

if TYPE_CHECKING:
    from .workflow import DefaultMetaWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()
KNOWLEDGE_BASE_DIR = (PACKAGE_DIR / "knowledge_base").resolve()

__all__ = [
    "KNOWLEDGE_BASE_DIR",
    "PROMPTS_DIR",
    "DefaultMetaWorkflow",
    "preflight_workflow_directory",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `DefaultMetaWorkflow` to avoid circular imports."""
    if name == "DefaultMetaWorkflow":
        from .workflow import DefaultMetaWorkflow

        return DefaultMetaWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
