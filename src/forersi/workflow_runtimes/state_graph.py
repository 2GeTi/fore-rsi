# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative multi-branch small-step state graph primitives shared across ForeRSI workflows.

Every stateful execution loop (`Explorer`, `Experimenter`, `Supervisor`, `Auditor`) declares its
entire control flow in one immutable `StateGraph` table mapping each `StepState` to:
  1. One dedicated Jinja2 prompt template (`None` for zero-token host wait states);
  2. The exact set of strong-typed MCP exit tools allowed to complete that small step;
  3. The exact set of allowed outgoing states (`allowed_next`) that the agent or causal outcome may
     choose next.

Keeping each step small, single-purpose, and explicitly branched prevents goal-shortcutting in
free-form mega-turns while giving agents full autonomy to route into primary literature study,
stepping-stone decoupling, fast screening probes, or full evaluation as empirical evidence demands.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from forersi.workflow_runtimes.step_tools import ExpectedToolCalls

__all__ = [
    "StateGraph",
    "StateTransitionError",
    "StepSpec",
    "TransitionRecord",
    "discover_workflow_state_graphs",
]


class StateTransitionError(ValueError):
    """Raised when a workflow driver or tool attempts an undeclared state transition."""


@dataclass(frozen=True, slots=True)
class StepSpec[StateT: StrEnum]:
    """Complete declarative contract for one focused small-step cognitive state."""

    state: StateT
    purpose: str
    template: str | None
    exit_tools: frozenset[str]
    allowed_next: frozenset[StateT]
    require_all_exit_tools: bool = False

    def expected_tool_calls(self, *, step_name: str | None = None) -> ExpectedToolCalls:
        """Build the `ExpectedToolCalls` gate enforcing this step's single-purpose exit contract."""
        if not self.exit_tools:
            raise ValueError(f"Wait/host state {self.state!r} does not issue LLM tool calls.")
        return ExpectedToolCalls(
            step=step_name or str(self.state),
            tools=self.exit_tools,
            require_all=self.require_all_exit_tools,
        )


@dataclass(frozen=True, slots=True)
class TransitionRecord[StateT: StrEnum]:
    """Immutable audit entry recording one validated state transition."""

    previous_state: StateT
    next_state: StateT
    trigger: str


class StateGraph[StateT: StrEnum]:
    """Immutable, self-verifying multi-branch small-step state transition table."""

    def __init__(
        self,
        name: str,
        specs: Mapping[StateT, StepSpec[StateT]] | tuple[StepSpec[StateT], ...],
        *,
        reset_origins: frozenset[StateT],
    ) -> None:
        """Validate graph completeness, referential integrity, and clean reset origins."""
        table: dict[StateT, StepSpec[StateT]] = (
            dict(specs) if isinstance(specs, Mapping) else {spec.state: spec for spec in specs}
        )
        if not table:
            raise ValueError(f"StateGraph {name!r} cannot be empty.")
        for state_key, spec in table.items():
            if state_key != spec.state:
                raise ValueError(
                    f"StateGraph {name!r} key {state_key!r} mismatches spec.state {spec.state!r}."
                )
            unknown_targets = spec.allowed_next - table.keys()
            if unknown_targets:
                raise ValueError(
                    f"StateGraph {name!r} state {state_key!r} references undefined targets: "
                    f"{sorted(str(t) for t in unknown_targets)}"
                )
            if spec.template is not None and not spec.exit_tools:
                raise ValueError(
                    f"StateGraph {name!r} LLM state {state_key!r} must declare at least one exit tool."
                )
        unknown_origins = reset_origins - table.keys()
        if not reset_origins or unknown_origins:
            raise ValueError(
                f"StateGraph {name!r} reset_origins must be non-empty and defined in table: "
                f"{sorted(str(o) for o in unknown_origins)}"
            )
        self.name = name
        self.specs: dict[StateT, StepSpec[StateT]] = table
        self.reset_origins: frozenset[StateT] = reset_origins

    def get(self, state: StateT) -> StepSpec[StateT]:
        """Return the `StepSpec` for `state`."""
        try:
            return self.specs[state]
        except KeyError as error:
            raise StateTransitionError(
                f"Unknown state {state!r} in StateGraph {self.name!r}."
            ) from error

    def validate_transition(
        self,
        current: StateT,
        target: StateT,
        *,
        trigger: str = "step_exit",
        is_kick_reset: bool = False,
        preserve_in_place: bool = False,
    ) -> TransitionRecord[StateT]:
        """Verify `current -> target` is declared (or targets a valid `reset_origins` on kick reset)."""
        current_spec = self.get(current)
        self.get(target)
        if is_kick_reset:
            if target not in self.reset_origins and not (
                preserve_in_place and target == current and current_spec.template is not None
            ):
                allowed = ", ".join(sorted(str(s) for s in self.reset_origins))
                raise StateTransitionError(
                    f"Kick reset in {self.name!r} must target a clean origin ({allowed}), got {target!r}."
                )
            return TransitionRecord(previous_state=current, next_state=target, trigger=trigger)
        if target not in current_spec.allowed_next:
            allowed = ", ".join(sorted(str(s) for s in current_spec.allowed_next))
            raise StateTransitionError(
                f"Illegal transition {current!r} -> {target!r} via {trigger!r} in {self.name!r} "
                f"(allowed outgoing branches: {allowed})."
            )
        return TransitionRecord(previous_state=current, next_state=target, trigger=trigger)


def discover_workflow_state_graphs(
    workflow_cls: type[object],
    package_dir: Path | None,
    *,
    workflow_obj: object | None = None,
) -> tuple[StateGraph[Any], ...]:
    """Discover all `StateGraph` instances declared across `workflow_cls` and opt-in resident `Coordinator`."""
    modules = []
    for base_cls in inspect.getmro(workflow_cls):
        if base_cls is object:
            continue
        module = inspect.getmodule(base_cls)
        if module is not None:
            modules.append(module)

    own_module = inspect.getmodule(workflow_cls)
    own_pkg = (
        (getattr(own_module, "__package__", None) or getattr(own_module, "__name__", None) or "")
        if own_module is not None
        else ""
    )
    raw_packages = [
        pkg
        for mod in modules
        if (pkg := getattr(mod, "__package__", None) or getattr(mod, "__name__", None))
    ]
    packages = [pkg for pkg in raw_packages if pkg != "forersi.workflow_runtimes"]
    if package_dir is not None and raw_packages and "." in raw_packages[0]:
        for py_file in sorted(package_dir.glob("*.py")):
            if py_file.stem != "__init__":
                with suppress(Exception):
                    importlib.import_module(f"{raw_packages[0]}.{py_file.stem}")

    found_by_id: dict[int, StateGraph[Any]] = {}
    ancestor_pkgs = frozenset(
        pkg for pkg in packages if own_pkg and pkg != own_pkg and own_pkg.startswith(f"{pkg}.")
    )
    non_ancestor_prefixes = tuple(f"{pkg}." for pkg in packages if pkg not in ancestor_pkgs)
    for mod_name, module in list(sys.modules.items()):
        if module is None:
            continue
        in_ancestor_direct = any(
            mod_name.startswith(f"{anc}.") and "." not in mod_name[len(anc) + 1 :]
            for anc in ancestor_pkgs
        )
        in_scope = (
            module in modules
            or mod_name in packages
            or in_ancestor_direct
            or (bool(non_ancestor_prefixes) and mod_name.startswith(non_ancestor_prefixes))
        )
        if not in_scope:
            continue
        for _, member_val in inspect.getmembers(module):
            if isinstance(member_val, StateGraph):
                found_by_id[id(member_val)] = member_val

    uses_resident = bool(
        getattr(workflow_obj, "uses_resident_coordinator", None)
        if workflow_obj is not None
        else getattr(workflow_cls, "uses_resident_coordinator", False)
    )
    attached_parent = (
        getattr(workflow_obj, "attached_parent", None) if workflow_obj is not None else None
    )
    if uses_resident and attached_parent is None:
        from forersi.workflow_runtimes.coordinator_loop import build_coordinator_state_graph

        wf_name = str(getattr(workflow_cls, "workflow_name", "workflow") or "workflow")
        coord_graph = build_coordinator_state_graph(wf_name)
        found_by_id[id(coord_graph)] = coord_graph
    return tuple(found_by_id.values())
