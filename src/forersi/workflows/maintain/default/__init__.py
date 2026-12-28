# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `forersi-maintain` workflow package for adaptive repository maintenance and blind PR review."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.knowledge.resolver import resolve_builtin_knowledge_dir

PROMPTS_DIR = (Path(__file__).resolve().parent / "prompts").resolve()
KNOWLEDGE_DIR = resolve_builtin_knowledge_dir("workflows")

if TYPE_CHECKING:
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "KNOWLEDGE_DIR",
    "PROMPTS_DIR",
    "ForersiMaintainWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve `ForersiMaintainWorkflow` lazily to avoid import cycles across agents and subflows."""
    if name == "ForersiMaintainWorkflow":
        from .workflow import ForersiMaintainWorkflow

        return ForersiMaintainWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
