# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Layer-3 repository maintenance workflows and deterministic craft audit engine."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .craft_audit import CraftAuditReport, ModuleStructureObservation, audit_fore_rsi_craft
    from .default import ForersiMaintainWorkflow

__all__ = [
    "CraftAuditReport",
    "ForersiMaintainWorkflow",
    "ModuleStructureObservation",
    "audit_fore_rsi_craft",
]


def __getattr__(name: str) -> object:
    """Resolve `ForersiMaintainWorkflow` and `craft_audit` symbols lazily without `runpy` collisions."""
    if name == "ForersiMaintainWorkflow":
        from .default import ForersiMaintainWorkflow

        return ForersiMaintainWorkflow
    if name in ("CraftAuditReport", "ModuleStructureObservation", "audit_fore_rsi_craft"):
        from . import craft_audit

        return getattr(craft_audit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
