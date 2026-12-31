# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-1 zero-token physical static checks (`StateGraph`, `.j2` templates, FastMCP schemas)."""

from __future__ import annotations

import inspect
import json
import sys
import tempfile
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from jinja2 import Environment, TemplateError
from jinja2 import nodes as jnodes

from forersi.agent_runtimes.tools.tool_mcp import create_tool_mcp
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.prompt_renderer import build_prompt_environment
from forersi.workflow_runtimes import loader
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.state_graph import StateGraph, discover_workflow_state_graphs
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .hygiene import check_workflow_hygiene
from .models import StateGraphSummary, WorkflowCheckBundle

__all__ = [
    "extract_and_lint_mcp_schemas",
    "verify_all_builtin_workflows",
    "verify_state_graph",
    "verify_workflow_contracts",
    "verify_workflow_templates",
]

_TEMPLATE_LINK_NODES = (jnodes.Extends, jnodes.Include, jnodes.Import, jnodes.FromImport)


def verify_workflow_contracts(
    workflow_spec: str | Path,
    *,
    task_file: Path | None = None,
    skills: Sequence[str] = (),
    knowledge: Sequence[str] = (),
    reference_workflow_specs: Sequence[str] = (),
) -> WorkflowCheckBundle:
    """Verify `StateGraph` topology, `.j2` templates, and FastMCP schemas at 0 LLM tokens."""
    canonical_spec = loader.canonicalize_workflow_spec(str(workflow_spec).strip())
    prior_no_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        workflow_cls = loader.load_workflow_class(canonical_spec)
        with tempfile.TemporaryDirectory(prefix="frsi-wf-check-") as temp_root:
            return _verify_loaded_workflow(
                workflow_cls,
                canonical_spec,
                Path(temp_root).resolve(),
                task_file=task_file,
                skills=skills,
                knowledge=knowledge,
                reference_workflow_specs=reference_workflow_specs,
            )
    finally:
        sys.dont_write_bytecode = prior_no_bytecode


def verify_all_builtin_workflows() -> dict[str, WorkflowCheckBundle]:
    """Verify every built-in workflow discovered under `src/forersi/workflows/`."""
    prior_no_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        with tempfile.TemporaryDirectory(prefix="frsi-builtin-check-") as temp_root:
            root = Path(temp_root).resolve()
            return {
                workflow_name: _verify_loaded_workflow(
                    loader.load_workflow_class(workflow_name),
                    workflow_name,
                    root / workflow_name,
                )
                for workflow_name in sorted(loader.discover_builtin_workflows())
            }
    finally:
        sys.dont_write_bytecode = prior_no_bytecode


def verify_state_graph(
    graph: StateGraph[Any],
    registered_tools: set[str],
    *,
    prompt_env: Environment | None = None,
    check_orphan_submits: bool = True,
) -> list[str]:
    """Verify `StateGraph` reachability, reset-origin liveness, template existence, and exit tools."""
    tag = f"[{graph.name}]"
    issues: list[str] = []
    states = set(graph.specs)
    origins = set(graph.reset_origins)
    reverse_edges: dict[Any, set[Any]] = {state: set() for state in states}

    for state, spec in graph.specs.items():
        if spec.template and prompt_env is not None and prompt_env.loader is not None:
            try:
                prompt_env.loader.get_source(prompt_env, spec.template)
            except TemplateError as error:
                issues.append(
                    f"[{graph.name}::{state}] Missing template `{spec.template}`: {error}"
                )
        if not spec.allowed_next:
            issues.append(f"{tag} Dead-end state `{state}` has empty `allowed_next`.")
        for next_state in spec.allowed_next:
            reverse_edges[next_state].add(state)

    def _walk(seeds: set[Any], neighbors: Callable[[Any], Any]) -> set[Any]:
        visited: set[Any] = set()
        queue: deque[Any] = deque(seeds)
        while queue:
            current = queue.popleft()
            if current not in visited:
                visited.add(current)
                queue.extend(nxt for nxt in neighbors(current) if nxt not in visited)
        return visited

    entry_seeds = origins | {next(iter(graph.specs))}
    reached = _walk(entry_seeds, lambda state: graph.specs[state].allowed_next)
    if unreachable := states - reached:
        issues.append(f"{tag} Unreachable state(s): {sorted(map(str, unreachable))}")
    if trapped := reached - _walk(origins, lambda state: reverse_edges[state]):
        issues.append(
            f"{tag} Livelock trap: {sorted(map(str, trapped))} cannot reach {sorted(map(str, origins))}."
        )

    all_exit_tools = {tool for spec in graph.specs.values() for tool in spec.exit_tools}
    for state, spec in graph.specs.items():
        if missing_tools := set(spec.exit_tools) - registered_tools:
            issues.append(
                f"{tag} State `{state}` has unregistered exit_tools {sorted(missing_tools)}."
            )
    if check_orphan_submits and (
        orphan_submits := {
            tool
            for tool in registered_tools
            if tool.startswith(("submit_", "complete_")) and tool not in all_exit_tools
        }
    ):
        issues.append(f"{tag} Orphan submit MCP tool(s) unbound: {sorted(orphan_submits)}")
    return issues


def extract_and_lint_mcp_schemas(
    workflow_name: str,
    role_name: str,
    agent: BaseAgent,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Compile live FastMCP tools for `agent` and validate JSON schema invariants."""
    tag = f"[{workflow_name}::{role_name}]"
    runtime_tools = list(agent.agent_runtime.tools)
    issues: list[str] = []
    seen_names: set[str] = set()
    for raw_tool in runtime_tools:
        tool_name = getattr(raw_tool, "__name__", "").strip()
        if not tool_name or tool_name in seen_names:
            issues.append(f"{tag} Invalid or duplicate MCP tool `{tool_name}`.")
        seen_names.add(tool_name)
    if not runtime_tools:
        return {}, issues
    try:
        mcp_server = create_tool_mcp(runtime_tools)
    except Exception as error:
        return {}, [*issues, f"{tag} FastMCP compile failed: {error}"]

    schemas: dict[str, dict[str, Any]] = {}
    tool_manager = getattr(mcp_server, "_tool_manager", None)
    for tool in tool_manager.list_tools() if tool_manager is not None else ():
        if not (tool.description or "").strip():
            issues.append(f"{tag} Tool `{tool.name}` lacks description.")
        try:
            json.dumps(tool.parameters)
        except TypeError as error:
            issues.append(f"{tag} Tool `{tool.name}` non-JSON schema: {error}")
            continue
        properties = tool.parameters.get("properties")
        if not isinstance(properties, Mapping):
            issues.append(f"{tag} Tool `{tool.name}` lacks `properties`.")
            properties = {}
        required_keys = tuple(tool.parameters.get("required", ()))
        if missing_required := set(required_keys) - set(properties):
            issues.append(f"{tag} Tool `{tool.name}` missing required {sorted(missing_required)}.")
        schemas[tool.name] = {"required": required_keys, "properties": dict(properties)}
    return schemas, issues


def verify_workflow_templates(
    workflow_name: str,
    prompts_dirs: Sequence[Path],
) -> tuple[int, list[str]]:
    """Verify `.j2` syntax, registered filters/tests, static links, and `{% block %}` overrides."""
    resolved_dirs = tuple(
        dict.fromkeys(Path(path).resolve() for path in prompts_dirs if Path(path).is_dir())
    )
    if not resolved_dirs:
        return 0, []
    prompt_env = build_prompt_environment(resolved_dirs)
    seen_templates: set[str] = set()
    issues: list[str] = []

    for root in resolved_dirs:
        for template_path in sorted(root.rglob("*.j2")):
            relative_name = template_path.relative_to(root).as_posix()
            if relative_name in seen_templates:
                continue
            seen_templates.add(relative_name)
            tag = f"[{workflow_name}::{relative_name}]"
            try:
                tree = prompt_env.parse(
                    template_path.read_text(encoding="utf-8"),
                    name=relative_name,
                    filename=str(template_path),
                )
            except TemplateError as error:
                issues.append(f"{tag} Jinja2 AST syntax error: {error}")
                continue
            issues.extend(
                f"{tag} Unregistered filter `| {filter_node.name}`."
                for filter_node in tree.find_all(jnodes.Filter)
                if filter_node.name not in prompt_env.filters
            )
            issues.extend(
                f"{tag} Unregistered test `is {test_node.name}`."
                for test_node in tree.find_all(jnodes.Test)
                if test_node.name not in prompt_env.tests
            )
            if prompt_env.loader is None:
                continue
            for link in tree.find_all(_TEMPLATE_LINK_NODES):
                target = getattr(link, "template", None)
                if not (
                    isinstance(target, jnodes.Const) and isinstance(target.value, str)
                ) or getattr(link, "ignore_missing", False):
                    continue
                try:
                    prompt_env.loader.get_source(prompt_env, target.value)
                except TemplateError as error:
                    issues.append(f"{tag} Broken template ref `{target.value}`: {error}")
                    continue
                if isinstance(link, jnodes.Extends):
                    parent_blocks, cycle_path = _inspect_extends_chain(
                        prompt_env,
                        relative_name,
                        target.value,
                    )
                    if cycle_path is not None:
                        issues.append(
                            f"{tag} Cyclic template inheritance detected: {' -> '.join(cycle_path)}."
                        )
                    elif dead_blocks := (
                        {block.name for block in tree.find_all(jnodes.Block)} - parent_blocks
                    ):
                        issues.append(
                            f"{tag} Dead block override(s) {sorted(dead_blocks)} in `{target.value}`."
                        )
    return len(seen_templates), list(dict.fromkeys(issues))


def _inspect_extends_chain(
    prompt_env: Environment,
    root_template: str,
    first_parent: str,
) -> tuple[set[str], list[str] | None]:
    """Collect inherited block names from `first_parent` while detecting cyclic `{% extends %}` chains."""
    loader_obj = prompt_env.loader
    if loader_obj is None:
        return set(), None
    blocks: set[str] = set()
    visited: set[str] = set()
    cycle: list[str] | None = None

    def _walk(current: str, stack: list[str]) -> None:
        nonlocal cycle
        if current in stack:
            if cycle is None:
                cycle = [*stack[stack.index(current) :], current]
            return
        if current in visited:
            return
        visited.add(current)
        next_stack = [*stack, current]
        with suppress(TemplateError):
            parsed = prompt_env.parse(loader_obj.get_source(prompt_env, current)[0], name=current)
            blocks.update(block.name for block in parsed.find_all(jnodes.Block))
            for extends_node in parsed.find_all(jnodes.Extends):
                if isinstance(extends_node.template, jnodes.Const) and isinstance(
                    extends_node.template.value, str
                ):
                    _walk(extends_node.template.value, next_stack)

    _walk(first_parent, [root_template])
    return blocks, cycle


def _collapse_nested_directories(directories: Sequence[Path]) -> tuple[Path, ...]:
    """Remove directories already contained inside another listed parent directory."""
    resolved = list(dict.fromkeys(path.resolve() for path in directories if path.is_dir()))
    return tuple(
        candidate
        for candidate in resolved
        if not any(other != candidate and candidate.is_relative_to(other) for other in resolved)
    )


def _resolve_coupled_inner_package_dir(
    workflow_cls: type[BaseWorkflow],
    *,
    task_text: str,
    builtins: Mapping[str, Any],
    reference_workflow_specs: Sequence[str] = (),
) -> Path | None:
    hook = getattr(workflow_cls.resolve_coupled_inner_workflow_spec, "__func__", None)
    base_hook = getattr(BaseWorkflow.resolve_coupled_inner_workflow_spec, "__func__", None)
    if hook is None or hook is base_hook:
        return None
    inner_spec = workflow_cls.resolve_coupled_inner_workflow_spec(
        task_text=task_text,
        reference_workflow_specs=reference_workflow_specs,
    )
    if not inner_spec:
        return None
    if inner_spec in builtins:
        return builtins[inner_spec].package_dir.resolve()
    if local_dir := loader.resolve_local_workflow_directory(inner_spec):
        return local_dir.resolve()
    with suppress(Exception):
        inner_cls = loader.load_workflow_class(loader.canonicalize_workflow_spec(inner_spec))
        if source_file := inspect.getsourcefile(inner_cls):
            return Path(source_file).resolve().parent
    return None


def _verify_loaded_workflow(
    workflow_cls: type[BaseWorkflow],
    workflow_spec: str,
    sandbox_root: Path,
    *,
    task_file: Path | None = None,
    skills: Sequence[str] = (),
    knowledge: Sequence[str] = (),
    reference_workflow_specs: Sequence[str] = (),
) -> WorkflowCheckBundle:
    workflow_name = workflow_cls.workflow_name
    outputs_dir = sandbox_root / "outputs"
    cache_dir = sandbox_root / "cache"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    user_task_path = (
        task_file.expanduser().resolve()
        if (task_file is not None and task_file.expanduser().is_file())
        else None
    )
    task_text = (
        user_task_path.read_text(encoding="utf-8", errors="replace")
        if user_task_path is not None
        else ""
    )
    effective_task = user_task_path or (sandbox_root / "task.md")
    if not effective_task.exists():
        effective_task.write_text("# Check Task\n", encoding="utf-8")

    builtins = loader.discover_builtin_workflows()
    package_dir = (
        builtins[workflow_spec].package_dir.resolve()
        if workflow_spec in builtins
        else loader.resolve_local_workflow_directory(workflow_spec)
    )
    if package_dir is None:
        with suppress(OSError, TypeError):
            if source_file := inspect.getsourcefile(workflow_cls):
                package_dir = Path(source_file).resolve().parent

    violations: list[str] = []
    if package_dir is not None and package_dir.is_dir():
        hygiene = check_workflow_hygiene(package_dir, knowledge_source="builtin")
        violations.extend(f"[{workflow_name}::hygiene] {item}" for item in hygiene.violations)

    workflow_obj: BaseWorkflow | None = None
    for reference_names in ((), ("synthetic-ref",)):
        if reference_names:
            synthetic_runtime = outputs_dir / "synthetic-ref" / "runtime"
            synthetic_runtime.mkdir(parents=True, exist_ok=True)
            (synthetic_runtime / "workflow.json").write_text(
                '{"session_name":"synthetic-ref","workflow_name":"task-default","state":"stopped"}\n',
                encoding="utf-8",
            )
        try:
            workflow_config = WorkflowConfig(
                workflow_name=workflow_name,
                task=effective_task,
                references=reference_names,
                skills=tuple(skills),
                knowledge=tuple(knowledge),
            )
            workflow_obj = WorkflowRunner(
                workflow_cls,
                workflow_config,
                f"check-{workflow_name}",
                outputs_dir,
                cache_dir=cache_dir,
            ).workflow
            break
        except ValueError as error:
            if reference_names or "--reference" not in str(error):
                raise
    assert workflow_obj is not None

    role_schemas: dict[str, dict[str, dict[str, Any]]] = {}
    probe_agent_config = AgentConfig()
    for role_name, role_cls in workflow_obj.agent_roles.items():
        lead_workgroup = (
            getattr(workflow_obj, "lead_workgroup_name", None)
            if getattr(workflow_obj, "lead_role_cls", None) is role_cls
            else None
        )
        if role_name == "Coordinator":
            workgroup = workflow_obj.workgroups.global_workgroup
        elif lead_workgroup:
            workgroup = workflow_obj.workgroups.ensure(str(lead_workgroup))
        else:
            workgroup_name = "knowledge" if role_name == "Knowledge" else f"{role_name.lower()}s"
            workgroup = workflow_obj.workgroups.ensure(workgroup_name)
        try:
            agent_instance = role_cls(
                f"{role_name.lower()}-1",
                workgroup,
                probe_agent_config,
                workflow=workflow_obj,
            )
        except Exception as error:
            violations.append(
                f"[{workflow_name}::{role_name}] Failed to instantiate `{role_cls.__name__}`: {error}"
            )
            continue
        schemas, issues = extract_and_lint_mcp_schemas(workflow_name, role_name, agent_instance)
        violations.extend(issues)
        role_schemas[role_name] = schemas

    active_prompts_fn = getattr(workflow_obj, "active_prompts_dirs", None)
    raw_prompt_dirs = (
        active_prompts_fn() if callable(active_prompts_fn) else workflow_obj.prompts_dirs
    )
    prompts_dirs = tuple(
        dict.fromkeys(Path(path).resolve() for path in raw_prompt_dirs if Path(path).is_dir())
    )
    prompt_env = build_prompt_environment(prompts_dirs) if prompts_dirs else None
    uses_resident_coordinator = bool(
        getattr(workflow_cls, "uses_resident_coordinator", False)
        and getattr(workflow_obj, "attached_parent", None) is None
    )

    state_graphs: list[StateGraphSummary] = []
    for graph in discover_workflow_state_graphs(
        workflow_cls, package_dir, workflow_obj=workflow_obj
    ):
        role_suffix = graph.name.rpartition("/")[2].strip().lower()
        graph_exits = {tool for spec in graph.specs.values() for tool in spec.exit_tools}
        matched_role, matched_tools = next(
            (
                (name, set(tools))
                for name, tools in role_schemas.items()
                if name.lower() == role_suffix
            ),
            ("Team", None),
        )
        if matched_tools is None:
            matched_role, matched_tools = next(
                (
                    (name, set(tools))
                    for name, tools in role_schemas.items()
                    if name != "Coordinator" and graph_exits and graph_exits.issubset(tools)
                ),
                ("Team", None),
            )
        if (
            matched_role == "Coordinator" or graph.name.lower().startswith("coordinator/")
        ) and not uses_resident_coordinator:
            continue
        if matched_tools is not None:
            violations.extend(verify_state_graph(graph, matched_tools, prompt_env=prompt_env))
        else:
            non_coord_tools = {
                tool
                for role_name, tools in role_schemas.items()
                if role_name != "Coordinator"
                for tool in tools
            }
            graph_issues = verify_state_graph(
                graph,
                non_coord_tools,
                prompt_env=prompt_env,
                check_orphan_submits=False,
            )
            violations.extend(graph_issues)
            if graph_exits and not any("unregistered exit_tools" in msg for msg in graph_issues):
                violations.append(
                    f"[{graph.name}] StateGraph could not be matched to any single non-Coordinator role "
                    f"(exit_tools={sorted(graph_exits)})."
                )
        steps = tuple(
            (
                str(state),
                spec.template or "",
                tuple(sorted(spec.exit_tools)),
                tuple(map(str, spec.allowed_next)),
            )
            for state, spec in graph.specs.items()
        )
        state_graphs.append(
            StateGraphSummary(
                graph_name=graph.name,
                role_name=matched_role,
                reset_origins=tuple(map(str, graph.reset_origins)),
                steps=steps,
            )
        )

    templates_checked, template_violations = verify_workflow_templates(workflow_name, prompts_dirs)
    violations.extend(template_violations)

    source_dirs: list[Path] = (
        [package_dir.resolve()] if (package_dir and package_dir.is_dir()) else []
    )
    for base_cls in inspect.getmro(type(workflow_obj)):
        if base_cls not in (object, BaseWorkflow) and getattr(
            base_cls, "__module__", ""
        ).startswith("forersi.workflows."):
            with suppress(OSError, TypeError):
                if (source_file := inspect.getsourcefile(base_cls)) and Path(
                    source_file
                ).resolve().parent.is_dir():
                    source_dirs.append(Path(source_file).resolve().parent)
    for companion_role in sorted(map(str, getattr(workflow_obj, "companion_role_names", ()))):
        sidecar_name = loader.companion_sidecar_workflow_name(companion_role)
        if sidecar_name and sidecar_name in builtins:
            source_dirs.append(builtins[sidecar_name].package_dir.resolve())
    if inner_dir := _resolve_coupled_inner_package_dir(
        workflow_cls,
        task_text=task_text,
        builtins=builtins,
        reference_workflow_specs=reference_workflow_specs,
    ):
        source_dirs.append(inner_dir)
    source_dirs.extend(prompts_dirs)
    source_dirs.append(Path(__file__).resolve().parents[1] / "standards")

    return WorkflowCheckBundle(
        workflow_spec=workflow_spec,
        workflow_name=workflow_name,
        package_dir=package_dir,
        source_dirs=_collapse_nested_directories(source_dirs),
        templates_checked=templates_checked,
        mcp_schemas=role_schemas,
        state_graphs=tuple(state_graphs),
        violations=tuple(dict.fromkeys(violations)),
        task_path=user_task_path,
    )
