# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-1 zero-token structural contract verification for ForeRSI workflows.

Validates strictly factual, zero-guesswork structural invariants:
  1. `StateGraph` topology, reachability, reset-origin liveness, template existence, and MCP
     exit-tool parity.
  2. Live FastMCP tool compilation and JSON schema validity on every workflow role.
  3. Jinja2 template syntax, registered filters/tests, transitive `{% extends %}`/`{% include %}`
     resolution, and dead `{% block %}` override detection.
  4. First-party Python import closure and lifecycle entrypoint indexing for the read-only source
     sandbox mounted during Layer-2 human/agent walkthroughs.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, TemplateError
from jinja2 import nodes as jnodes

from forersi.agent_runtimes.tools.tool_mcp import create_tool_mcp
from forersi.utils.prompt_renderer import (
    build_prompt_environment,
    invalidate_prompt_template_snapshots,
)
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.runtime.loader import BUILTIN_WORKFLOWS_ROOT
from forersi.workflow_runtimes.state_graph import StateGraph

from .models import (
    ConversationContinuityKind,
    LifecycleEntrypoint,
    LifecycleStage,
    StateGraphSummary,
    StateStepSummary,
)

__all__ = [
    "WorkflowIntrospectionUnit",
    "clear_static_contract_caches",
    "cluster_lifecycle_entrypoints",
    "collect_first_party_import_closure",
    "collect_template_chain_asts",
    "extract_and_lint_mcp_schemas",
    "format_display_path",
    "get_cached_prompt_environment",
    "infer_role_continuity_policy",
    "match_role_for_graph",
    "summarize_companion_turn_gates",
    "summarize_state_graph",
    "verify_state_graph",
    "verify_workflow_templates_ast",
]

_NESTED_MUSTACHE_RE = re.compile(r"\{[{%][^}%]*\{\{")
_HTML_COMMENT_JINJA_RE = re.compile(r"<!--[\s\S]*?\{[{%][\s\S]*?-->")

_PROMPT_ENV_CACHE: dict[tuple[Path, ...], Environment] = {}
_PARSED_MODULE_CACHE: dict[tuple[Path, int], _ParsedPythonModule] = {}
_WORKFLOW_RUNTIMES_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class WorkflowIntrospectionUnit:
    """Live sandbox workflow instance paired with its instantiated role agents."""

    scope_name: str
    workflow_obj: BaseWorkflow
    package_dir: Path | None
    role_instances: Mapping[str, BaseAgent]
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]]
    is_companion: bool = False


@dataclass(frozen=True, slots=True)
class _FunctionRecord:
    qualname: str
    class_name: str | None
    func_name: str
    is_async: bool
    lineno: int
    docstring_head: str
    reset_lines: tuple[int, ...]
    rotation_lines: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _ParsedPythonModule:
    path: Path
    display_path: str
    module_name: str
    imports: Mapping[str, tuple[str, str | None]]
    functions: tuple[_FunctionRecord, ...]


def clear_static_contract_caches() -> None:
    """Release per-verification AST, Jinja2, and non-builtin template snapshot caches."""
    dynamic_prompt_dirs = tuple(
        sorted(
            {
                path
                for dirs in _PROMPT_ENV_CACHE
                for path in dirs
                if not path.is_relative_to(BUILTIN_WORKFLOWS_ROOT)
                and not path.is_relative_to(_WORKFLOW_RUNTIMES_ROOT)
            }
        )
    )
    _PARSED_MODULE_CACHE.clear()
    _PROMPT_ENV_CACHE.clear()
    if dynamic_prompt_dirs:
        invalidate_prompt_template_snapshots(dynamic_prompt_dirs)


def get_cached_prompt_environment(search_dirs: Sequence[Path]) -> Environment:
    """Return a cached Jinja2 `Environment` keyed by resolved `search_dirs`."""
    normalized = tuple(dict.fromkeys(Path(p).resolve() for p in search_dirs))
    cached = _PROMPT_ENV_CACHE.get(normalized)
    if cached is None:
        cached = build_prompt_environment(normalized)
        _PROMPT_ENV_CACHE[normalized] = cached
    return cached


def format_display_path(path: Path) -> str:
    """Format `path` relative to `src/forersi/` when inside ForeRSI, else compact relative path."""
    posix = path.resolve().as_posix()
    for anchor in ("/src/forersi/", "/forersi/"):
        if anchor in posix:
            return posix.split(anchor, 1)[1]
    parts = path.resolve().parts
    return "/".join(parts[-3:]) if len(parts) >= 3 else path.name


# ---------------------------------------------------------------------------
# 1. StateGraph Topology, Reachability & MCP Exit-Tool Parity
# ---------------------------------------------------------------------------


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
    """Convert a runtime `StateGraph` into a serializable `StateGraphSummary`."""
    origins = {str(item) for item in graph.reset_origins}
    steps = tuple(
        StateStepSummary(
            state=str(state),
            template=spec.template or "",
            purpose=spec.purpose,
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
        reset_origins=tuple(str(item) for item in graph.reset_origins),
        steps=steps,
        source_workflow=source_workflow,
        is_companion=is_companion,
    )


def summarize_companion_turn_gates(
    *,
    lead_cls: type[BaseAgent],
    role_name: str,
    sidecar_name: str,
    only_sidecar_dirs: Sequence[Path],
    prefixes: Sequence[str],
    continuity_kind: ConversationContinuityKind = "per_invocation_blind_reset",
    is_companion: bool = True,
    registered_step_tools: Sequence[str] = (),
) -> StateGraphSummary | None:
    """Summarize `ExpectedToolCalls` or `step_models` turn gates into a `StateGraphSummary`."""
    gates = [
        member_val
        for _, member_val in inspect.getmembers(lead_cls)
        if isinstance(member_val, ExpectedToolCalls)
    ]
    if gates:
        gates.sort(key=lambda item: item.step)
    elif registered_step_tools:
        gates = [
            ExpectedToolCalls(step=tool_name, tools=frozenset({tool_name}))
            for tool_name in registered_step_tools
        ]
    else:
        return None

    step_templates: list[str] = []
    seen_tpls: set[str] = set()
    for root in only_sidecar_dirs:
        for prefix in prefixes:
            role_dir = root / prefix
            if role_dir.is_dir():
                for j2_path in sorted(role_dir.glob("*.j2")):
                    if j2_path.name != "system.j2" and not j2_path.name.startswith("_"):
                        rel = j2_path.relative_to(root).as_posix()
                        if rel not in seen_tpls:
                            seen_tpls.add(rel)
                            step_templates.append(rel)

    default_tpl = step_templates[0] if len(step_templates) == 1 else f"{prefixes[0]}/system.j2"
    scope_prefix = (
        f"Companion `{sidecar_name}`" if is_companion else f"`{sidecar_name}` `{role_name}`"
    )
    is_reset = continuity_kind != "continuous_with_watermark_rotation"

    def _match_gate_template(idx: int, gate: ExpectedToolCalls) -> str:
        if len(step_templates) == 1:
            return step_templates[0]
        tokens = {
            tok
            for raw in (gate.step, *gate.tools)
            for tok in re.split(r"[^a-z0-9]+", raw.lower())
            if tok and tok not in {"submit", "complete", "check", "verify", "turn", "rsi"}
        }
        best_tpl: str | None = None
        best_score = 0
        for tpl in step_templates:
            stem_tokens = {tok for tok in re.split(r"[^a-z0-9]+", Path(tpl).stem.lower()) if tok}
            score = len(tokens & stem_tokens)
            if score > best_score:
                best_score = score
                best_tpl = tpl
        if best_tpl is not None:
            return best_tpl
        if len(step_templates) == len(gates):
            return step_templates[idx]
        return default_tpl

    allowed_all = tuple(gate.step for gate in gates)
    steps = tuple(
        StateStepSummary(
            state=gate.step,
            template=_match_gate_template(idx, gate),
            purpose=f"{scope_prefix} turn gated by `{', '.join(sorted(gate.tools))}`.",
            exit_tools=tuple(sorted(gate.tools)),
            allowed_next=allowed_all if len(gates) > 1 else (gate.step,),
            require_all_exit_tools=gate.require_all,
            is_reset_origin=(
                is_reset
                if idx == 0
                else ((is_reset and len(gates) == 1) or "pass" not in gate.step)
            ),
        )
        for idx, gate in enumerate(gates)
    )
    reset_origins = tuple(step.state for step in steps if step.is_reset_origin) or (steps[0].state,)
    return StateGraphSummary(
        graph_name=f"{sidecar_name}/{role_name.lower()}",
        role_name=role_name,
        reset_origins=reset_origins,
        steps=steps,
        source_workflow=sidecar_name,
        is_companion=is_companion,
    )


def verify_state_graph(
    graph: StateGraph[Any],
    registered_tools: set[str],
    *,
    prompt_env: Environment | None = None,
    allow_helper_submit_tools: set[str] | None = None,
) -> list[str]:
    """Verify WF-net reachability, hot-to-cold liveness, templates, and MCP exit-tool parity."""
    findings: list[str] = []
    states = set(graph.specs)
    origins = set(graph.reset_origins)
    in_degree = dict.fromkeys(states, 0)
    reverse_edges: dict[Any, set[Any]] = {state: set() for state in states}

    for state, spec in graph.specs.items():
        if spec.template and prompt_env is not None and prompt_env.loader is not None:
            try:
                prompt_env.loader.get_source(prompt_env, spec.template)
            except TemplateError as err:
                findings.append(
                    f"[{graph.name}::{state}] Missing template `{spec.template}`: {err}"
                )
        if not spec.allowed_next:
            findings.append(f"[{graph.name}] Dead-end state `{state}` has empty `allowed_next`.")
        for next_state in spec.allowed_next:
            reverse_edges[next_state].add(state)
            if next_state != state:
                in_degree[next_state] += 1

    def _walk_reachable(seeds: set[Any], neighbors_fn: Callable[[Any], Any]) -> set[Any]:
        visited: set[Any] = set()
        queue: deque[Any] = deque(seeds)
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in neighbors_fn(cur):
                if nxt not in visited:
                    queue.append(nxt)
        return visited

    entry_seeds = (
        origins | {next(iter(graph.specs))} | {s for s, deg in in_degree.items() if deg == 0}
    )
    reached = _walk_reachable(entry_seeds, lambda s: graph.specs[s].allowed_next)
    dead = states - reached
    if dead:
        findings.append(
            f"[{graph.name}] Dead or unreachable state(s): {sorted(str(s) for s in dead)}"
        )

    can_reach_origin = _walk_reachable(origins, lambda s: reverse_edges[s])
    trapped = reached - can_reach_origin
    if trapped:
        findings.append(
            f"[{graph.name}] Livelock trap: hot state(s) {sorted(str(s) for s in trapped)} "
            f"cannot reach reset_origins {sorted(str(o) for o in origins)}."
        )

    all_exit_tools = {tool for spec in graph.specs.values() for tool in spec.exit_tools}
    for state, spec in graph.specs.items():
        missing = set(spec.exit_tools) - registered_tools
        if missing:
            findings.append(
                f"[{graph.name}] State `{state}` has unregistered exit_tools {sorted(missing)}."
            )

    allowed_helpers = allow_helper_submit_tools or set()
    orphan_submits = {
        tool
        for tool in registered_tools
        if tool.startswith(("submit_", "complete_"))
        and tool not in all_exit_tools
        and tool not in allowed_helpers
    }
    if orphan_submits:
        findings.append(
            f"[{graph.name}] Orphan submit MCP tool(s) unbound in StateGraph: {sorted(orphan_submits)}"
        )
    return findings


# ---------------------------------------------------------------------------
# 2. Live FastMCP Tool Schema Extraction & Linter
# ---------------------------------------------------------------------------


def extract_and_lint_mcp_schemas(
    workflow_name: str,
    role_name: str,
    agent_instance: BaseAgent,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Extract live FastMCP JSON schemas and verify descriptions, required keys, and JSON safety."""
    runtime_tools = list(agent_instance.agent_runtime.tools)
    issues: list[str] = []
    seen_raw: set[str] = set()
    for raw_fn in runtime_tools:
        raw_name = getattr(raw_fn, "__name__", "").strip()
        if not raw_name:
            issues.append(f"[{workflow_name}::{role_name}] Registered MCP tool has empty name.")
        elif raw_name in seen_raw:
            issues.append(
                f"[{workflow_name}::{role_name}] Duplicate MCP tool registration `{raw_name}`."
            )
        else:
            seen_raw.add(raw_name)

    if not runtime_tools:
        return {}, issues

    try:
        mcp_server = create_tool_mcp(runtime_tools)
    except Exception as exc:
        issues.append(
            f"[{workflow_name}::{role_name}] FastMCP failed to compile tool schemas: {exc}"
        )
        return {}, issues

    schemas: dict[str, dict[str, Any]] = {}
    tool_manager = getattr(mcp_server, "_tool_manager", None)
    registered_tools = tool_manager.list_tools() if tool_manager is not None else ()

    for tool in registered_tools:
        description = (tool.description or "").strip()
        if not description:
            issues.append(
                f"[{workflow_name}::{role_name}] MCP tool `{tool.name}` has empty description."
            )
        try:
            json.dumps(tool.parameters)
        except TypeError as err:
            issues.append(
                f"[{workflow_name}::{role_name}] Tool `{tool.name}` schema non-JSON: {err}"
            )
            continue

        raw_props = tool.parameters.get("properties")
        if isinstance(raw_props, Mapping):
            properties = raw_props
        else:
            properties = {}
            issues.append(f"[{workflow_name}::{role_name}] Tool `{tool.name}` lacks `properties`.")

        required_keys = tuple(tool.parameters.get("required", ()))
        for param_name, param_schema in properties.items():
            if not isinstance(param_schema, Mapping):
                issues.append(
                    f"[{workflow_name}::{role_name}] Tool `{tool.name}` param `{param_name}` empty schema."
                )
                continue
            has_text = bool(
                str(param_schema.get("description") or param_schema.get("title") or "").strip()
            )
            has_shape = bool(
                param_schema.get("type") or param_schema.get("anyOf") or param_schema.get("$ref")
            )
            if not (has_text or has_shape):
                issues.append(
                    f"[{workflow_name}::{role_name}] Tool `{tool.name}` param `{param_name}` empty schema."
                )

        missing_required = set(required_keys) - set(properties)
        if missing_required:
            issues.append(
                f"[{workflow_name}::{role_name}] Tool `{tool.name}` required "
                f"{sorted(missing_required)} missing from `properties`."
            )

        first_line = description.splitlines()[0] if description else ""
        schemas[tool.name] = {
            "description": first_line,
            "parameters": tool.parameters,
            "required": required_keys,
            "properties": dict(properties),
        }
    return schemas, issues


# ---------------------------------------------------------------------------
# 3. Jinja2 Template Syntax, Inheritance & Block-Override Verification
# ---------------------------------------------------------------------------


def collect_template_chain_asts(
    env: Environment,
    template_name: str,
) -> tuple[jnodes.Template, ...]:
    """Parse `template_name` plus transitive `{% extends %}` / `{% include %}` / `{% import %}`."""
    if env.loader is None:
        return ()
    visited: set[str] = set()
    trees: list[jnodes.Template] = []
    queue: deque[str] = deque([template_name])
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        try:
            source, filename, _ = env.loader.get_source(env, cur)
            parsed = env.parse(source, name=cur, filename=filename)
        except TemplateError:
            continue
        trees.append(parsed)
        for link in (
            *parsed.find_all(jnodes.Extends),
            *parsed.find_all(jnodes.Include),
            *parsed.find_all(jnodes.Import),
            *parsed.find_all(jnodes.FromImport),
        ):
            t_node = getattr(link, "template", None)
            if (
                isinstance(t_node, jnodes.Const)
                and isinstance(t_node.value, str)
                and t_node.value not in visited
            ):
                queue.append(t_node.value)
    return tuple(trees)


def verify_workflow_templates_ast(
    workflow_name: str,
    prompts_dirs: Sequence[Path],
    role_tool_map: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    *,
    include_prefixes: frozenset[str] | None = None,
    extra_search_dirs: Sequence[Path] = (),
    uses_resident_coordinator: bool = True,
) -> tuple[int, int, list[str], list[str]]:
    """Parse every `.j2` template into Jinja2 AST and verify syntax, includes, filters, and blocks."""
    del role_tool_map, uses_resident_coordinator
    resolved_dirs = tuple(Path(p).resolve() for p in prompts_dirs if Path(p).is_dir())
    if not resolved_dirs:
        return 0, 0, [], []

    search_dirs = tuple(
        dict.fromkeys(
            (*resolved_dirs, *(Path(p).resolve() for p in extra_search_dirs if Path(p).is_dir()))
        )
    )
    env = get_cached_prompt_environment(search_dirs)
    seen: set[str] = set()
    branch_count = 0
    violations: list[str] = []

    for root in resolved_dirs:
        for j2_path in sorted(root.rglob("*.j2")):
            rel_name = j2_path.relative_to(root).as_posix()
            role_prefix = rel_name.split("/", 1)[0] if "/" in rel_name else ""
            if include_prefixes is not None and role_prefix not in include_prefixes:
                continue
            if rel_name in seen:
                continue
            seen.add(rel_name)
            raw_text = j2_path.read_text(encoding="utf-8")

            if _NESTED_MUSTACHE_RE.search(raw_text):
                violations.append(
                    f"[{workflow_name}::{rel_name}] Nested `{{{{` inside Jinja directive."
                )
            if _HTML_COMMENT_JINJA_RE.search(raw_text):
                violations.append(
                    f"[{workflow_name}::{rel_name}] HTML comment wraps active Jinja directive (use `{{# ... #}}`)."
                )
            try:
                tree = env.parse(raw_text, name=rel_name, filename=str(j2_path))
            except TemplateError as err:
                violations.append(f"[{workflow_name}::{rel_name}] Jinja2 AST syntax error: {err}")
                continue

            for if_node in tree.find_all(jnodes.If):
                branch_count += 1 + len(if_node.elif_) + int(bool(if_node.else_))
            for f_node in tree.find_all(jnodes.Filter):
                if f_node.name not in env.filters:
                    violations.append(
                        f"[{workflow_name}::{rel_name}] Unregistered Jinja filter `| {f_node.name}`."
                    )
            for t_node in tree.find_all(jnodes.Test):
                if t_node.name not in env.tests:
                    violations.append(
                        f"[{workflow_name}::{rel_name}] Unregistered Jinja test `is {t_node.name}`."
                    )
            if env.loader is not None:
                for link in (
                    *tree.find_all(jnodes.Extends),
                    *tree.find_all(jnodes.Include),
                    *tree.find_all(jnodes.Import),
                    *tree.find_all(jnodes.FromImport),
                ):
                    target = getattr(link, "template", None)
                    if isinstance(target, jnodes.Const) and isinstance(target.value, str):
                        if getattr(link, "ignore_missing", False):
                            continue
                        try:
                            env.loader.get_source(env, target.value)
                        except TemplateError as err:
                            violations.append(
                                f"[{workflow_name}::{rel_name}] Broken template reference `{target.value}`: {err}"
                            )
                            continue
                        if isinstance(link, jnodes.Extends):
                            parent_asts = collect_template_chain_asts(env, target.value)
                            parent_blocks = {
                                blk.name
                                for p_ast in parent_asts
                                for blk in p_ast.find_all(jnodes.Block)
                            }
                            child_blocks = {blk.name for blk in tree.find_all(jnodes.Block)}
                            dead_blocks = child_blocks - parent_blocks
                            if dead_blocks:
                                violations.append(
                                    f"[{workflow_name}::{rel_name}] Dead block override(s) "
                                    f"{sorted(dead_blocks)} missing in `{target.value}`."
                                )

    return len(seen), branch_count, list(dict.fromkeys(violations)), []


# ---------------------------------------------------------------------------
# 4. First-Party Import Closure & Read-Only Sandbox Navigation Indexing
# ---------------------------------------------------------------------------


def collect_first_party_import_closure(
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
    *,
    max_hops: int = 1,
) -> tuple[Path, ...]:
    """Collect direct `forersi.workflow_runtimes.*` and `forersi.reporting.*` Python files."""
    own_modules = _collect_workflow_python_modules(workflow_obj, package_dir)
    own_paths = {m.path for m in own_modules}
    forersi_src = Path(__file__).resolve().parents[3]

    seed_files: list[Path] = []
    for base_cls in inspect.getmro(type(workflow_obj)):
        if base_cls is object:
            continue
        mod_name = getattr(base_cls, "__module__", "")
        if mod_name.startswith("forersi.workflow_runtimes."):
            with suppress(TypeError, OSError):
                src = Path(inspect.getsourcefile(base_cls) or "").resolve()
                if src.is_file() and src not in own_paths:
                    seed_files.append(src)

    visited = set(own_paths) | set(seed_files)
    discovered = list(seed_files)
    frontier: list[_ParsedPythonModule] = list(own_modules) + [
        m for p in seed_files if (m := _load_parsed_python_module(p)) is not None
    ]

    for _ in range(max_hops):
        next_frontier: list[_ParsedPythonModule] = []
        for mod in frontier:
            for tmod, tsym in mod.imports.values():
                if not tmod.startswith(("forersi.workflow_runtimes", "forersi.reporting")):
                    continue
                if ".workflow_check" in tmod:
                    continue
                candidates = [forersi_src / f"{tmod.replace('.', '/')}.py"]
                if tsym:
                    candidates.insert(0, forersi_src / f"{tmod.replace('.', '/')}/{tsym}.py")
                for cand in candidates:
                    if cand.is_file():
                        resolved = cand.resolve()
                        if resolved not in visited and resolved.name != "__init__.py":
                            visited.add(resolved)
                            discovered.append(resolved)
                            if (parsed := _load_parsed_python_module(resolved)) is not None:
                                next_frontier.append(parsed)
                        break
        frontier = next_frontier
    return tuple(sorted(dict.fromkeys(discovered)))


def cluster_lifecycle_entrypoints(
    *,
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
    mount_prefix_resolver: Callable[[Path], str],
    coupled_inner_name: str | None = None,
) -> tuple[LifecycleEntrypoint, ...]:
    """Map real workflow/MRO functions onto the 5 walkthrough stages for `INDEX.md`."""
    modules = _collect_workflow_python_modules(workflow_obj, package_dir)
    entries: list[LifecycleEntrypoint] = []
    seen_stage_counts: dict[str, int] = {}

    for mod in modules:
        rel_mount = mount_prefix_resolver(mod.path)
        for fn in mod.functions:
            low = fn.func_name.lower()
            if low.startswith("__") and low != "__init__":
                continue
            stage: LifecycleStage | None = None
            if coupled_inner_name and any(
                k in low for k in ("switch", "overlay", "inner", "archive", "rollback", "graduat")
            ):
                stage = "5_coupled_boundary"
            elif any(
                k in low
                for k in ("checkpoint", "resume", "restore", "recover", "standby", "reset", "rotat")
            ):
                stage = "4_resume_and_recovery"
            elif low in (
                "run",
                "run_workflow",
                "setup",
                "bootstrap",
                "initialize",
                "prepare_worktree",
                "on_start",
            ) or any(k in low for k in ("bootstrap", "cold_start", "init_session", "foundation")):
                stage = "1_cold_start_bootstrap"
            elif any(
                k in low
                for k in (
                    "loop",
                    "step",
                    "turn",
                    "dispatch",
                    "schedule",
                    "slot",
                    "capacity",
                    "explore",
                    "experiment",
                )
            ):
                stage = "2_steady_state_dispatch"
            elif any(
                k in low
                for k in (
                    "verdict",
                    "blind_check",
                    "review",
                    "converge",
                    "retire",
                    "mature",
                    "promot",
                    "watchdog",
                    "escalat",
                    "arbitrat",
                    "supervis",
                )
            ):
                stage = "3_convergence_and_oversight"

            if stage is None or seen_stage_counts.get(stage, 0) >= 5:
                continue
            seen_stage_counts[stage] = seen_stage_counts.get(stage, 0) + 1
            entries.append(
                LifecycleEntrypoint(
                    stage=stage,
                    qualname=fn.qualname,
                    mounted_location=f"{rel_mount}:{fn.lineno}",
                    summary=fn.docstring_head
                    or f"{'async ' if fn.is_async else ''}def {fn.func_name}",
                )
            )
    entries.sort(key=lambda e: (e.stage, e.mounted_location))
    return tuple(entries)


def infer_role_continuity_policy(
    *,
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
    role_name: str,
    agent_instance: BaseAgent,
    role_tools: set[str],
) -> tuple[ConversationContinuityKind, tuple[str, ...], tuple[str, ...]]:
    """Infer conversation continuity policy (`reset_conversation` vs watermark rotation) for a role."""
    modules = _collect_workflow_python_modules(workflow_obj, package_dir)
    if isinstance(workflow_obj, LeadCheckerPoolWorkflow) and role_name.lower() == "checker":
        return "per_invocation_blind_reset", ("LeadCheckerPoolWorkflow.checker_blind_turn",), ()

    reset_sites: list[str] = []
    rot_sites: list[str] = []
    r_low = role_name.lower()
    cls_low = type(agent_instance).__name__.lower().removesuffix("agent")

    for mod in modules:
        for fn in mod.functions:
            fn_low = fn.qualname.lower()
            matches_role = r_low in fn_low or (cls_low and cls_low in fn_low) or len(modules) <= 2
            if not matches_role:
                continue
            for ln in fn.reset_lines:
                reset_sites.append(f"{mod.display_path}:{ln}")
            for ln in fn.rotation_lines:
                rot_sites.append(f"{mod.display_path}:{ln}")

    resets = tuple(dict.fromkeys(reset_sites))
    rots = tuple(dict.fromkeys(rot_sites))
    if rots:
        return "continuous_with_watermark_rotation", resets, rots
    if resets:
        return "continuous_until_reset_origin", resets, rots
    if not role_tools and "subagent" in type(agent_instance).__name__.lower():
        return "ephemeral_subagent", (), ()
    return "continuous_session_resident", (), ()


def _collect_workflow_python_modules(
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
) -> tuple[_ParsedPythonModule, ...]:
    py_files: list[Path] = []
    seen_dirs: set[Path] = set()
    if package_dir is not None and package_dir.is_dir():
        resolved_pkg = package_dir.resolve()
        seen_dirs.add(resolved_pkg)
        for p in sorted(resolved_pkg.rglob("*.py")):
            py_files.append(p.resolve())

    for base_cls in inspect.getmro(type(workflow_obj)):
        if base_cls in (object, BaseWorkflow):
            continue
        mod_name = getattr(base_cls, "__module__", "")
        if mod_name.split(".", 1)[0] in (
            "builtins",
            "abc",
            "typing",
            "collections",
            "enum",
            "dataclasses",
            "pydantic",
        ):
            continue
        if mod_name.startswith("forersi.") and not mod_name.startswith("forersi.workflows."):
            continue
        with suppress(TypeError, OSError):
            src = inspect.getsourcefile(base_cls)
            if not src:
                continue
            src_path = Path(src).resolve()
            if "/site-packages/" in src_path.as_posix() or "/lib/python" in src_path.as_posix():
                continue
            parent = src_path.parent
            if parent not in seen_dirs and parent.is_dir():
                seen_dirs.add(parent)
                for p in sorted(parent.glob("*.py")):
                    py_files.append(p.resolve())
            else:
                py_files.append(src_path)

    parsed: list[_ParsedPythonModule] = []
    seen_paths: set[Path] = set()
    for p in py_files:
        if p not in seen_paths and (m := _load_parsed_python_module(p)) is not None:
            seen_paths.add(p)
            parsed.append(m)
    return tuple(parsed)


def _infer_python_module_name(path: Path) -> str:
    posix = path.as_posix()
    for anchor in ("/src/forersi/", "/forersi/"):
        if anchor in posix:
            rel = "forersi/" + posix.split(anchor, 1)[1]
            mod = rel[:-3].replace("/", ".")
            return mod[:-9] if mod.endswith(".__init__") else mod
    return f"custom_wf.{path.stem}"


def _fast_dotted_name(expr: ast.AST) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        parts = [expr.attr]
        cur = expr.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            parts.reverse()
            return ".".join(parts)
        return f".{'.'.join(reversed(parts))}"
    return ""


def _load_parsed_python_module(path: Path) -> _ParsedPythonModule | None:
    try:
        resolved = path.resolve()
        stat = resolved.stat()
    except OSError:
        return None
    cache_key = (resolved, stat.st_mtime_ns)
    if (cached := _PARSED_MODULE_CACHE.get(cache_key)) is not None:
        return cached
    try:
        source = resolved.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(resolved))
    except (OSError, UnicodeError, SyntaxError):
        return None

    mod_name = _infer_python_module_name(resolved)
    pkg_parts = mod_name.split(".")[:-1]
    imports: dict[str, tuple[str, str | None]] = {}
    functions: list[_FunctionRecord] = []

    def _index_fn(
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        cls_name: str | None,
    ) -> None:
        qual = f"{cls_name}.{fn_node.name}" if cls_name else fn_node.name
        doc = (ast.get_docstring(fn_node) or "").strip().splitlines()
        doc_head = doc[0].strip()[:100] if doc else ""
        resets: list[int] = []
        rotations: list[int] = []
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Call):
                dotted = _fast_dotted_name(sub.func)
                if dotted.endswith(".reset_conversation") or dotted == "reset_conversation":
                    resets.append(sub.lineno)
                elif any(
                    tok in dotted.lower()
                    for tok in ("rotate_conversation", "watermark_rotat", "maybe_rotate")
                ):
                    rotations.append(sub.lineno)
        functions.append(
            _FunctionRecord(
                qualname=qual,
                class_name=cls_name,
                func_name=fn_node.name,
                is_async=isinstance(fn_node, ast.AsyncFunctionDef),
                lineno=fn_node.lineno,
                docstring_head=doc_head,
                reset_lines=tuple(resets),
                rotation_lines=tuple(rotations),
            )
        )

    for top in tree.body:
        if isinstance(top, ast.Import):
            for alias in top.names:
                imports[alias.asname or alias.name.split(".", 1)[0]] = (alias.name, None)
        elif isinstance(top, ast.ImportFrom):
            base = top.module or ""
            if top.level > 0:
                keep = max(0, len(pkg_parts) - (top.level - 1))
                prefix = ".".join(pkg_parts[:keep])
                base = f"{prefix}.{base}".strip(".") if prefix else base
            for alias in top.names:
                if alias.name != "*":
                    imports[alias.asname or alias.name] = (base, alias.name)
        elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _index_fn(top, None)
        elif isinstance(top, ast.ClassDef):
            for item in top.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _index_fn(item, top.name)

    parsed_mod = _ParsedPythonModule(
        path=resolved,
        display_path=format_display_path(resolved),
        module_name=mod_name,
        imports=imports,
        functions=tuple(functions),
    )
    _PARSED_MODULE_CACHE[cache_key] = parsed_mod
    return parsed_mod
