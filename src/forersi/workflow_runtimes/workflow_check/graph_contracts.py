# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative `StateGraph` discovery, WF-net reachability/liveness checks, and topology summaries."""

from __future__ import annotations

import importlib
import inspect
import sys
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.state_graph import StateGraph

from .models import ConversationContinuityKind, StateGraphSummary, StateStepSummary

__all__ = [
    "describe_companion_continuity",
    "discover_workflow_state_graphs",
    "match_role_for_graph",
    "summarize_companion_turn_gates",
    "summarize_state_graph",
    "verify_state_graph",
]


def discover_workflow_state_graphs(
    workflow_cls: type[BaseWorkflow],
    package_dir: Path | None,
) -> tuple[StateGraph[Any], ...]:
    """Discover all `StateGraph` instances declared across `workflow_cls` and base packages."""
    modules = []
    for base_cls in inspect.getmro(workflow_cls):
        if base_cls is object:
            continue
        module = inspect.getmodule(base_cls)
        if module is not None:
            modules.append(module)

    packages = [
        pkg
        for mod in modules
        if (pkg := getattr(mod, "__package__", None) or getattr(mod, "__name__", None))
    ]
    if package_dir is not None and packages and "." in packages[0]:
        for py_file in sorted(package_dir.glob("*.py")):
            if py_file.stem != "__init__":
                with suppress(Exception):
                    importlib.import_module(f"{packages[0]}.{py_file.stem}")

    found_by_id: dict[int, StateGraph[Any]] = {}
    prefixes = tuple(f"{pkg}." for pkg in packages)
    for mod_name, module in list(sys.modules.items()):
        if module is None:
            continue
        in_scope = (
            module in modules
            or mod_name in packages
            or (bool(prefixes) and mod_name.startswith(prefixes))
        )
        if not in_scope:
            continue
        for _, member_val in inspect.getmembers(module):
            if isinstance(member_val, StateGraph):
                found_by_id[id(member_val)] = member_val
    return tuple(found_by_id.values())


def verify_state_graph(
    graph: StateGraph[Any],
    registered_tools: set[str],
    *,
    allow_helper_submit_tools: set[str] | None = None,
) -> list[str]:
    """Check WF-net reachability, Microsoft P hot-to-cold liveness, and MCP exit-tool parity.

    Called by `verify_loaded_workflow` and workflow contract verifiers.

    Verification flow:
        build forward & reverse transition edges --> walk reachable states from `reset_origins`
          --> report unreachable dead states --> walk reverse edges from `reset_origins`
          --> report livelock traps unable to return to cold anchor --> verify MCP exit tools
    """
    findings: list[str] = []
    states = set(graph.specs)
    origins = set(graph.reset_origins)
    in_degree = dict.fromkeys(states, 0)
    reverse_edges: dict[Any, set[Any]] = {state: set() for state in states}

    for state, spec in graph.specs.items():
        if not spec.allowed_next:
            findings.append(f"[{graph.name}] Dead-end state `{state}` has empty `allowed_next`.")
        for next_state in spec.allowed_next:
            reverse_edges[next_state].add(state)
            if next_state != state:
                in_degree[next_state] += 1

    def walk_reachable(seeds: set[Any], neighbors_fn: Callable[[Any], Any]) -> set[Any]:
        visited: set[Any] = set()
        queue: deque[Any] = deque(seeds)
        while queue:
            current = queue.popleft()
            if current in visited:
                continue
            visited.add(current)
            for neighbor in neighbors_fn(current):
                if neighbor not in visited:
                    queue.append(neighbor)
        return visited

    entry_seeds = (
        origins
        | {next(iter(graph.specs))}
        | {state for state, deg in in_degree.items() if deg == 0}
    )
    reached = walk_reachable(entry_seeds, lambda state: graph.specs[state].allowed_next)
    dead_states = states - reached
    if dead_states:
        findings.append(
            f"[{graph.name}] Dead or unreachable state(s): {sorted(str(s) for s in dead_states)}"
        )

    can_reach_origin = walk_reachable(origins, lambda state: reverse_edges[state])
    trapped_states = reached - can_reach_origin
    if trapped_states:
        findings.append(
            f"[{graph.name}] Livelock trap: hot state(s) "
            f"{sorted(str(s) for s in trapped_states)} cannot reach reset_origins "
            f"{sorted(str(o) for o in origins)}."
        )

    all_exit_tools = {tool for spec in graph.specs.values() for tool in spec.exit_tools}
    for state, spec in graph.specs.items():
        missing_tools = set(spec.exit_tools) - registered_tools
        if missing_tools:
            findings.append(
                f"[{graph.name}] State `{state}` has unregistered exit_tools {sorted(missing_tools)}."
            )

    allowed_helpers = allow_helper_submit_tools or set()
    orphan_submit_tools = {
        tool
        for tool in registered_tools
        if tool.startswith(("submit_", "complete_"))
        and tool not in all_exit_tools
        and tool not in allowed_helpers
    }
    if orphan_submit_tools:
        findings.append(
            f"[{graph.name}] Orphan submit MCP tool(s) unbound in StateGraph: "
            f"{sorted(orphan_submit_tools)}"
        )
    return findings


def match_role_for_graph(
    graph: StateGraph[Any],
    role_schemas: Mapping[str, Mapping[str, Any]],
) -> tuple[str, set[str] | None]:
    """Match a `StateGraph` by `<workflow>/<role>` name or exit tools to its owning role."""
    role_suffix = graph.name.rpartition("/")[2].strip().lower()
    for role_name, tools in role_schemas.items():
        if role_name.lower() == role_suffix:
            return role_name, set(tools)

    exit_tools = {tool for spec in graph.specs.values() for tool in spec.exit_tools}
    for role_name, tools in role_schemas.items():
        if role_name != "Coordinator" and exit_tools and exit_tools.issubset(tools):
            return role_name, set(tools)
    return "Team", None


def summarize_state_graph(
    graph: StateGraph[Any],
    role_name: str,
    source_workflow: str,
    *,
    is_companion: bool = False,
) -> StateGraphSummary:
    """Convert a runtime `StateGraph` into an immutable `StateGraphSummary` for TUI & STPA views."""
    origins = {str(item) for item in graph.reset_origins}
    step_summaries = tuple(
        StateStepSummary(
            state=str(state),
            purpose=spec.purpose,
            template=spec.template or "",
            exit_tools=tuple(sorted(spec.exit_tools)),
            allowed_next=tuple(str(nxt) for nxt in spec.allowed_next),
            require_all_exit_tools=spec.require_all_exit_tools,
            is_reset_origin=(str(state) in origins),
        )
        for state, spec in graph.specs.items()
    )
    return StateGraphSummary(
        graph_name=graph.name,
        role_name=role_name,
        source_workflow=source_workflow,
        reset_origins=tuple(str(item) for item in graph.reset_origins),
        steps=step_summaries,
        is_companion=is_companion,
    )


def describe_companion_continuity(
    role_name: str,
    continuity_kind: ConversationContinuityKind | None,
) -> str:
    """Describe a companion sidecar turn gate using its actual extracted Python continuity policy."""
    if continuity_kind == "unconditional_per_turn_reset":
        return (
            f"Unconditional per-turn reset {role_name} loop (`reset_conversation` after every turn)"
        )
    if continuity_kind == "per_invocation_blind_reset":
        return f"On-demand blind-reset {role_name} gate (`reset_conversation` per invocation)"
    if continuity_kind == "continuous_watermark_rotated":
        return f"Continuous watermark-rotated {role_name} supervision loop"
    if continuity_kind == "conditional_fault_reset":
        return f"Fault-reset {role_name} supervision turn"
    return f"Companion {role_name} supervision turn"


def summarize_companion_turn_gates(
    *,
    lead_cls: type[BaseAgent],
    role_name: str,
    sidecar_name: str,
    only_sidecar_dirs: Sequence[Path],
    prefixes: Sequence[str],
    continuity_kind: ConversationContinuityKind | None = None,
) -> StateGraphSummary | None:
    """Build a `StateGraphSummary` from `ExpectedToolCalls` gates declared on a companion role."""
    gates: list[ExpectedToolCalls] = []
    for _, member_val in inspect.getmembers(lead_cls):
        if isinstance(member_val, ExpectedToolCalls):
            gates.append(member_val)
    if not gates:
        return None
    gates.sort(key=lambda item: item.step)

    step_templates: list[str] = []
    for root in only_sidecar_dirs:
        for prefix in prefixes:
            role_dir = root / prefix
            if not role_dir.is_dir():
                continue
            for j2_path in sorted(role_dir.glob("*.j2")):
                if j2_path.name != "system.j2":
                    step_templates.append(j2_path.relative_to(root).as_posix())

    default_tpl = step_templates[0] if len(step_templates) == 1 else f"{prefixes[0]}/system.j2"
    continuity_prefix = describe_companion_continuity(role_name, continuity_kind)

    steps = tuple(
        StateStepSummary(
            state=gate.step,
            purpose=f"{continuity_prefix} requiring `{', '.join(sorted(gate.tools))}`.",
            template=default_tpl,
            exit_tools=tuple(sorted(gate.tools)),
            allowed_next=(gate.step,),
            require_all_exit_tools=gate.require_all,
            is_reset_origin=(continuity_kind != "continuous_watermark_rotated"),
        )
        for gate in gates
    )
    return StateGraphSummary(
        graph_name=f"{sidecar_name}/{role_name.lower()}",
        role_name=role_name,
        source_workflow=sidecar_name,
        reset_origins=tuple(step.state for step in steps),
        steps=steps,
        is_companion=True,
    )
