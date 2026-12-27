# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Check candidate workflow AST overlay compatibility, import isolation, and <1ms rollback.

Verification flow:
    workflow.py source + local modules --> audit_overlay_compatibility (structural & local-import checks)
                                       --> OverlayHostSimulator.validate_turn
                                             +-- WorkflowValidationError --> keep overlay active
                                             +-> runtime defect ---------> <1ms rollback to baseline
"""

from __future__ import annotations

import ast
import textwrap
from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass

__all__ = [
    "HOT_SWITCH_INCOMPATIBLE_OVERRIDES",
    "UNDELEGATED_LOOP_OVERRIDES",
    "OverlayAuditReport",
    "OverlayHostSimulator",
    "WorkflowValidationError",
    "audit_overlay_compatibility",
]

HOT_SWITCH_INCOMPATIBLE_OVERRIDES: frozenset[str] = frozenset(
    {
        "__init__",
        "agent_roles",
        "extra_subflow_workers",
    }
)
UNDELEGATED_LOOP_OVERRIDES: frozenset[str] = frozenset({"run_workflow"})


class WorkflowValidationError(ValueError):
    """Intentional submission rejection returned to the agent without rolling back the overlay."""


@dataclass(frozen=True, slots=True)
class OverlayAuditReport:
    """Static import-isolation and live hot-switch compatibility diagnosis for `workflow.py`."""

    defined_members: tuple[str, ...]
    incompatible_overrides: tuple[str, ...]
    undelegated_overrides: tuple[str, ...]
    unportable_imports: tuple[str, ...]

    @property
    def is_live_overlay_compatible(self) -> bool:
        """Return `True` when zero structural blockers, loop overrides, or leaky imports exist."""
        return (
            not self.incompatible_overrides
            and not self.undelegated_overrides
            and not self.unportable_imports
        )


def audit_overlay_compatibility(
    source_text: str,
    *,
    package_local_modules: Set[str] = frozenset(),
) -> OverlayAuditReport:
    """Inspect `workflow.py` AST for hot-switch blockers and leaky intra-package imports.

    Flow:
        parse AST --> allow installed third-party packages while flagging bare unprefixed
                      imports of `package_local_modules` and parent-escaping `level > 1` imports
                  --> check ClassDef members against HOT_SWITCH_INCOMPATIBLE_OVERRIDES and
                      UNDELEGATED_LOOP_OVERRIDES

    Called before writing `<candidate-dir>` to `runtime/.workflow-switch`. Mirrors
    `compile_workflow_overlay` in `src/forersi/workflows/task/default/overlay.py`.
    """
    tree = ast.parse(textwrap.dedent(source_text))
    defined: list[str] = []
    incompatible: list[str] = []
    undelegated: list[str] = []
    bad_imports: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".", 1)[0]
                if top_pkg in package_local_modules:
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 1:
                rel_target = "." * node.level + (node.module or "")
                bad_imports.append(rel_target)
            elif node.level == 0 and node.module is not None:
                top_pkg = node.module.split(".", 1)[0]
                if top_pkg in package_local_modules:
                    bad_imports.append(node.module)

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for member in node.body:
            symbol = _extract_member_name(member)
            if symbol is None:
                continue
            defined.append(symbol)
            if symbol in HOT_SWITCH_INCOMPATIBLE_OVERRIDES:
                incompatible.append(symbol)
            elif symbol in UNDELEGATED_LOOP_OVERRIDES:
                undelegated.append(symbol)

    return OverlayAuditReport(
        defined_members=tuple(defined),
        incompatible_overrides=tuple(incompatible),
        undelegated_overrides=tuple(undelegated),
        unportable_imports=tuple(sorted(set(bad_imports))),
    )


class OverlayHostSimulator:
    """Simulates `TaskDefaultWorkflow` exception routing and sub-millisecond pointer rollback."""

    __slots__ = ("_active_hook", "_baseline_hook", "status")

    def __init__(self, baseline_hook: Callable[[Mapping[str, float]], None]) -> None:
        self._baseline_hook = baseline_hook
        self._active_hook = baseline_hook
        self.status = "baseline"

    def mount_overlay(self, candidate_hook: Callable[[Mapping[str, float]], None]) -> None:
        """Activate `candidate_hook` on the simulated host."""
        self._active_hook = candidate_hook
        self.status = "active"

    def validate_turn(self, submission: Mapping[str, float]) -> tuple[str, str]:
        """Run active validation hook and partition expected domain errors from code defects.

        Flow:
            call _active_hook(submission)
              +-- returns None -----------------> ("accepted", status)
              +-- raises WorkflowValidationError -> ("rejected:<msg>", "active")
              +-> raises other Exception -------> restore _baseline_hook in <1ms & re-validate
        """
        try:
            self._active_hook(submission)
            return ("accepted", self.status)
        except WorkflowValidationError as exc:
            return (f"rejected:{exc}", self.status)
        except Exception as exc:
            self._active_hook = self._baseline_hook
            self.status = f"rolled_back:{type(exc).__name__}"
            self._active_hook(submission)
            return ("accepted_after_rollback", self.status)


def _extract_member_name(statement: ast.stmt) -> str | None:
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return statement.name
    if isinstance(statement, ast.Assign):
        for target in statement.targets:
            if isinstance(target, ast.Name):
                return target.id
    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
        return statement.target.id
    return None
