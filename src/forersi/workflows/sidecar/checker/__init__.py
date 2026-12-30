# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-checker` workflow for fresh-context cross-family blind verification."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .attach import ATTACHED_SIDECAR_NAME, AttachedCheckerSidecar
    from .checker import (
        CheckerNextStep,
        CheckerOutcome,
        PublicationCandidateSpec,
        PublicationCheck,
        PublicationVerdict,
        SubmissionIntent,
        TaskStopConfirmation,
    )
    from .workflow import SidecarCheckerWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()

__all__ = [
    "ATTACHED_SIDECAR_NAME",
    "PACKAGE_DIR",
    "PROMPTS_DIR",
    "AttachedCheckerSidecar",
    "CheckerNextStep",
    "CheckerOutcome",
    "PublicationCandidateSpec",
    "PublicationCheck",
    "PublicationVerdict",
    "SidecarCheckerWorkflow",
    "SubmissionIntent",
    "TaskStopConfirmation",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `SidecarCheckerWorkflow`, `AttachedCheckerSidecar`, and verdict schemas."""
    if name == "SidecarCheckerWorkflow":
        from .workflow import SidecarCheckerWorkflow

        return SidecarCheckerWorkflow
    if name in ("ATTACHED_SIDECAR_NAME", "AttachedCheckerSidecar"):
        from . import attach

        return getattr(attach, name)
    if name in (
        "CheckerNextStep",
        "CheckerOutcome",
        "PublicationCandidateSpec",
        "PublicationCheck",
        "PublicationVerdict",
        "SubmissionIntent",
        "TaskStopConfirmation",
    ):
        from . import checker

        return getattr(checker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
