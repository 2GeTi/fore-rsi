# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-1 zero-token compiler static analysis for Python + Jinja2 workflow contracts."""

from __future__ import annotations

import ast
import difflib
import importlib.util
import inspect
import json
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, TemplateError, meta
from jinja2 import nodes as jnodes
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from forersi.agent_runtimes.tool_mcp import create_tool_mcp
from forersi.utils.prompt_renderer import build_prompt_environment
from forersi.workflow_runtimes import inflight_pulse, session_monitor
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import lineage_queries
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.state_graph import StateGraph, discover_workflow_state_graphs

from .models import (
    AsyncBlockingChain,
    CadenceParameterFact,
    CapacityBoundaryProfile,
    CapacityBoundaryRow,
    CapacityFindingKind,
    ConversationContinuityKind,
    LatchClosureFinding,
    LifecycleEntrypoint,
    LifecycleStage,
    PromptCallSiteBinding,
    RoleLifecycleSummary,
    StateGraphSummary,
    StateStepSummary,
    WakeupSubscriptionFact,
)

__all__ = [
    "WorkflowIntrospectionUnit",
    "analyze_async_blocking_chains",
    "analyze_state_latches",
    "audit_rendered_prompt_tool_drift",
    "clear_static_contract_caches",
    "cluster_lifecycle_entrypoints",
    "collect_first_party_import_closure",
    "collect_template_chain_asts",
    "extract_and_lint_mcp_schemas",
    "extract_lifecycle_and_wakeups",
    "extract_prompt_call_site_bindings",
    "format_display_path",
    "get_cached_prompt_environment",
    "infer_role_continuity_policy",
    "match_role_for_graph",
    "probe_capacity_functions",
    "summarize_companion_turn_gates",
    "summarize_state_graph",
    "verify_call_site_template_variables",
    "verify_state_graph",
    "verify_workflow_templates_ast",
]

_NESTED_MUSTACHE_RE = re.compile(r"\{[{%][^}%]*\{\{")
_HTML_COMMENT_JINJA_RE = re.compile(r"<!--[\s\S]*?\{[{%][\s\S]*?-->")
_BACKTICK_CALL_RE = re.compile(r"`([a-z][a-z0-9_]{2,})\s*\(([^`\n]{0,160})\)`")
_DIRECTIVE_TOOL_RE = re.compile(
    r"\b(?:call|calling|invoke|invoking|use|using|submit\s+via|via\s+the|tool)\s+"
    r"`([a-z][a-z0-9_]{2,})(?:\s*\([^`\n]{0,160}\))?`(?!\s*\.)",
    re.IGNORECASE,
)
_AGENT_ACTION_TOOL_RE = re.compile(
    r"^(?:submit|complete|request|update|track|claim|release|switch|adopt|"
    r"retire|escalate|promote|steer|authorize|relay|confirm)_[a-z0-9_]+$"
)
_NEGATED_TOOL_CONTEXT_RE = re.compile(
    r"(?:\bdo\s+not\b|\bdon't\b|\bnever\b|\bwithout\b|\binstead\s+of\b|\brather\s+than\b"
    r"|\bno\b|\bnot\b|\bcannot\b|\bavoid\b|\bforbid\w*\b|\bpeer\b|\banother\s+role\b"
    r"|\bother\s+role\b|\bdownstream\b|\bupstream\b)",
    re.IGNORECASE,
)
_NON_MCP_IDENTIFIERS: frozenset[str] = frozenset(
    [
        "read",
        "write",
        "edit",
        "bash",
        "grep",
        "find",
        "ls",
        "glob",
        "multiedit",
        "todowrite",
        "todoread",
        "webfetch",
        "websearch",
        "python",
        "python3",
        "pytest",
        "ruff",
        "git",
        "cargo",
        "uv",
        "main",
        "init",
        "run",
        "run_step",
        "reset_conversation",
        "send_message",
        "register_agent_tool",
        "run_subworkflow",
        "to_thread",
        "sleep",
        "print",
        "open",
        "len",
        "max",
        "min",
        "sum",
        "any",
        "all",
        "dict",
        "list",
        "set",
        "tuple",
        "str",
        "int",
        "float",
        "bool",
    ]
)
_RUNTIME_INJECTED_TEMPLATE_VARS: frozenset[str] = frozenset(
    [
        "loop",
        "range",
        "dict",
        "lipsum",
        "cycler",
        "joiner",
        "namespace",
        "true",
        "false",
        "none",
        "telemetry_header",
        "working_register",
        "turn1_briefing",
        "operator_guidance",
        "task_description",
        "task_spec",
        "session_dir",
        "shared_dir",
        "workspace_dir",
        "knowledge_dir",
        "knowledge_store",
        "session_knowledge",
        "mounted_knowledge",
        "role_name",
        "agent_id",
        "turn_index",
    ]
)
_S1_BLOCKING_SINKS: frozenset[str] = frozenset(
    [
        "subprocess.run",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "os.system",
        "time.sleep",
        "urllib.request.urlopen",
        "requests.get",
        "requests.post",
        "requests.put",
        "requests.delete",
        "requests.request",
        "httpx.get",
        "httpx.post",
    ]
)
_S2_TREE_WALK_SINKS: frozenset[str] = frozenset({"os.walk"})

_PROMPT_ENV_CACHE: dict[tuple[Path, ...], Environment] = {}
_PARSED_MODULE_CACHE: dict[tuple[Path, int], _ParsedPythonModule] = {}
_KNOWN_MCP_UNIVERSE_CACHE: list[frozenset[str]] = []


@dataclass(frozen=True, slots=True)
class WorkflowIntrospectionUnit:
    """Live sandbox workflow instance paired with its instantiated role agents for static analysis."""

    scope_name: str
    workflow_obj: BaseWorkflow
    package_dir: Path | None
    role_instances: Mapping[str, BaseAgent]
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]]
    is_companion: bool = False


@dataclass(frozen=True, slots=True)
class _CallEdge:
    kind: str  # "sink_s1" | "sink_s2" | "name" | "self" | "attr"
    target: Any
    lineno: int
    in_loop: bool


@dataclass(frozen=True, slots=True)
class _FunctionRecord:
    qualname: str
    class_name: str | None
    func_name: str
    is_async: bool
    lineno: int
    end_lineno: int
    docstring_head: str
    ast_node: ast.FunctionDef | ast.AsyncFunctionDef
    called_names: frozenset[str]
    called_methods: frozenset[str]
    call_edges: tuple[_CallEdge, ...]
    offloaded_targets: frozenset[str]
    self_attr_types: Mapping[str, str]
    reset_lines: tuple[int, ...]
    unconditional_loop_reset_lines: tuple[int, ...]
    rotation_lines: tuple[int, ...]
    wakeup_calls: tuple[tuple[str, int, Mapping[str, str]], ...]


@dataclass(frozen=True, slots=True)
class _ParsedPythonModule:
    path: Path
    display_path: str
    module_name: str
    tree: ast.Module
    imports: Mapping[str, tuple[str, str | None]]
    string_symbols: Mapping[str, str]
    class_tool_names: Mapping[str, str]
    class_bases: Mapping[str, tuple[str, ...]]
    class_attr_types: Mapping[str, Mapping[str, str]]
    functions: tuple[_FunctionRecord, ...]
    fn_by_qual: Mapping[str, _FunctionRecord]


def clear_static_contract_caches() -> None:
    """Release per-verification AST and Jinja2 caches so long-lived hosts retain zero AST bloat."""
    _PARSED_MODULE_CACHE.clear()
    _PROMPT_ENV_CACHE.clear()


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
# 3. Jinja2 AST Verification & Bidirectional FastMCP Tool-Drift Parity
# ---------------------------------------------------------------------------


def collect_template_chain_asts(
    env: Environment,
    template_name: str,
) -> tuple[jnodes.Template, ...]:
    """Parse `template_name` plus transitive `{% extends %}` / `{% include %}` / `{% import %}`."""
    return tuple(tree for _, tree in _collect_named_template_chain(env, template_name))


def _collect_named_template_chain(
    env: Environment,
    template_name: str,
) -> tuple[tuple[str, jnodes.Template], ...]:
    if env.loader is None:
        return ()
    visited: set[str] = set()
    trees: list[tuple[str, jnodes.Template]] = []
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
        label = format_display_path(Path(filename)) if filename else cur
        trees.append((label, parsed))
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
    role_tool_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    include_prefixes: frozenset[str] | None = None,
    extra_search_dirs: Sequence[Path] = (),
    uses_resident_coordinator: bool = True,
) -> tuple[int, int, list[str], list[str]]:
    """Parse every `.j2` template into Jinja2 AST and verify syntax, includes, filters, and tools."""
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
    advisories: list[str] = []
    resident_only = {"coordinator/system.j2", "coordinator/turn.j2"}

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

            if not uses_resident_coordinator and rel_name in resident_only:
                continue
            role_schemas = role_tool_map.get(role_prefix)
            if role_schemas is not None and env.loader is not None:
                for src_label, chain_tree in _collect_named_template_chain(env, rel_name):
                    uncond_text = _extract_unconditional_template_text(chain_tree)
                    v_list, a_list = audit_rendered_prompt_tool_drift(
                        f"{workflow_name}::{rel_name}",
                        uncond_text,
                        role_schemas,
                        workflow_all_role_schemas=role_tool_map,
                        source_file_label=src_label,
                    )
                    violations.extend(v_list)
                    advisories.extend(a_list)

    return len(seen), branch_count, list(dict.fromkeys(violations)), list(dict.fromkeys(advisories))


def _extract_unconditional_template_text(tree: jnodes.Template) -> str:
    """Extract `TemplateData` outside `{% if %}` branches padded to preserve source line numbers."""
    chunks: list[tuple[int, str]] = []

    def _walk(nodes_seq: Sequence[jnodes.Node]) -> None:
        for node in nodes_seq:
            if isinstance(node, jnodes.If):
                continue
            if isinstance(node, jnodes.TemplateData):
                chunks.append((node.lineno, node.data))
            elif isinstance(node, jnodes.Output):
                _walk(node.nodes)
            elif isinstance(node, (jnodes.Block, jnodes.For, jnodes.Macro)):
                _walk(node.body)

    _walk(tree.body)
    if not chunks:
        return ""
    lines: list[str] = []
    cur_line = 1
    for lineno, text in chunks:
        if lineno > cur_line:
            lines.append("\n" * (lineno - cur_line))
            cur_line = lineno
        lines.append(text)
        cur_line += text.count("\n")
    return "".join(lines)


def _discover_known_mcp_tool_universe() -> frozenset[str]:
    """Scan built-in `workflows/` and `workflow_runtimes/` once (< 5ms) for all MCP tool names."""
    if _KNOWN_MCP_UNIVERSE_CACHE:
        return _KNOWN_MCP_UNIVERSE_CACHE[0]
    forersi_root = Path(__file__).resolve().parents[2]
    reg_re = re.compile(r"register_agent_tool\(\s*(?:self\.)?([a-z][a-z0-9_]+)")
    attr_re = re.compile(r"\btool_name\b(?:\s*:\s*[^=\n]+)?\s*=\s*[\"']([a-z][a-z0-9_]+)[\"']")
    found: set[str] = set()
    for sub in ("workflows", "workflow_runtimes"):
        root = forersi_root / sub
        if not root.is_dir():
            continue
        for py_file in root.rglob("*.py"):
            if "knowledge" in py_file.parts and sub != "workflows":
                continue
            if "workflow_check" in py_file.parts:
                continue
            with suppress(OSError, UnicodeError):
                src = py_file.read_text(encoding="utf-8")
                found.update(reg_re.findall(src))
                found.update(attr_re.findall(src))
    universe = frozenset(t for t in found if t and not t.startswith("_"))
    _KNOWN_MCP_UNIVERSE_CACHE.append(universe)
    return universe


def audit_rendered_prompt_tool_drift(
    section_label: str,
    rendered_text: str,
    role_schemas: Mapping[str, Mapping[str, Any]],
    *,
    workflow_all_role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    source_file_label: str | None = None,
) -> tuple[list[str], list[str]]:
    """Verify tool invocations in `rendered_text` against the active role's FastMCP tool schemas."""
    violations: list[str] = []
    advisories: list[str] = []
    role_tools = set(role_schemas)
    known_universe = _discover_known_mcp_tool_universe()
    peer_tools: set[str] = set()
    if workflow_all_role_schemas:
        for schemas in workflow_all_role_schemas.values():
            peer_tools.update(schemas)
    all_known_mcp = known_universe | peer_tools | role_tools

    in_fence = False
    for line_no, raw_line in enumerate(rendered_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped:
            continue

        candidates: list[tuple[str, str | None, int, bool]] = []
        for m in _BACKTICK_CALL_RE.finditer(raw_line):
            candidates.append((m.group(1), m.group(2), m.start(), True))
        for m in _DIRECTIVE_TOOL_RE.finditer(raw_line):
            candidates.append((m.group(1), None, m.start(), False))

        for tool_name, arg_blob, pos, is_call_syntax in candidates:
            if tool_name in _NON_MCP_IDENTIFIERS or "_" not in tool_name:
                continue
            prefix_window = raw_line[max(0, pos - 64) : pos]
            if _NEGATED_TOOL_CONTEXT_RE.search(prefix_window):
                continue
            loc = f"{source_file_label}:{line_no}" if source_file_label else f"line {line_no}"
            if tool_name not in role_tools:
                # Flag any unregistered MCP tool in known universe, action-verb pattern, or explicit directive
                has_directive = bool(
                    re.search(
                        r"\b(?:call|calling|invoke|invoking|use|using|submit\s+via|via\s+the|tool)\s*$",
                        raw_line[max(0, pos - 24) : pos],
                        re.IGNORECASE,
                    )
                )
                is_action_verb = is_call_syntax and bool(_AGENT_ACTION_TOOL_RE.match(tool_name))
                if (
                    tool_name in all_known_mcp
                    or is_action_verb
                    or (is_call_syntax and has_directive)
                ):
                    violations.append(
                        f"[{section_label}] ({loc}) Prompt instructs calling unregistered MCP tool "
                        f"`{tool_name}` (registered on role: {sorted(role_tools)})."
                    )
                continue

            if arg_blob and "=" in arg_blob:
                props = set(role_schemas[tool_name].get("properties", ()))
                for kw_match in re.finditer(r"(?<![=!<>])\b([a-z][a-z0-9_]*)\s*=(?!=)", arg_blob):
                    kw = kw_match.group(1)
                    if props and kw not in props:
                        violations.append(
                            f"[{section_label}] ({loc}) Tool `{tool_name}` call passes unknown kwarg "
                            f"`{kw}=` not in schema properties `{sorted(props)}`."
                        )
    return violations, advisories


# ---------------------------------------------------------------------------
# 4. Python Call-Site Dict SSA -> Jinja2 Variable Binding & Sticky Booleans
# ---------------------------------------------------------------------------


def extract_prompt_call_site_bindings(
    *,
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
    state_graphs: Sequence[StateGraphSummary],
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    role_prefixes: Mapping[str, Sequence[str]] | None = None,
    role_lifecycles: Sequence[RoleLifecycleSummary] = (),
) -> tuple[PromptCallSiteBinding, ...]:
    """Trace `render_*_prompt` and `run_step` call sites via intraprocedural Dict SSA."""
    modules = _collect_workflow_python_modules(workflow_obj, package_dir)
    if not modules:
        return ()

    step_to_template: dict[str, tuple[str, str]] = {}
    template_to_role: dict[str, str] = {}
    for g in state_graphs:
        for st in g.steps:
            if st.template:
                short = st.state.split(".")[-1]
                step_to_template[short] = (st.template, g.role_name)
                step_to_template[short.lower()] = (st.template, g.role_name)
                step_to_template[st.state] = (st.template, g.role_name)
                step_to_template[st.state.lower()] = (st.template, g.role_name)
                template_to_role[st.template] = g.role_name

    role_by_prefix: dict[str, str] = {}
    for r_name in role_schemas:
        role_by_prefix[r_name.lower()] = r_name
        role_by_prefix[r_name.lower().removesuffix("agent")] = r_name
    if role_prefixes:
        for r_name, pfxs in role_prefixes.items():
            for pfx in pfxs:
                role_by_prefix[pfx.lower()] = r_name

    continuity_by_role = {lc.role_name: lc.continuity_kind for lc in role_lifecycles}
    global_strings, global_tools = _collect_workflow_symbol_tables(modules)

    render_methods = {"render_role_prompt", "render_prompt", "render_worker_prompt", "run_step"}
    bindings: list[PromptCallSiteBinding] = []
    for mod in modules:
        strings = {**global_strings, **mod.string_symbols}
        tools = {**global_tools, **mod.class_tool_names}
        for fn_rec in mod.functions:
            if not (
                (fn_rec.called_methods & render_methods)
                or "render_prompt_from_dirs" in fn_rec.called_names
            ):
                continue
            bindings.extend(
                _trace_fn_prompt_bindings(
                    fn_rec=fn_rec,
                    mod=mod,
                    strings=strings,
                    class_tools=tools,
                    step_to_template=step_to_template,
                    template_to_role=template_to_role,
                    role_by_prefix=role_by_prefix,
                    continuity_by_role=continuity_by_role,
                )
            )
    return tuple(bindings)


def _collect_workflow_symbol_tables(
    modules: Sequence[_ParsedPythonModule],
) -> tuple[dict[str, str], dict[str, str]]:
    strings: dict[str, str] = {}
    class_tools: dict[str, str] = {}
    forersi_src = Path(__file__).resolve().parents[3]
    seen = {m.module_name for m in modules}
    extras: list[_ParsedPythonModule] = []
    for mod in modules:
        for tmod, _ in mod.imports.values():
            if tmod.startswith("forersi.workflows.") and tmod not in seen:
                seen.add(tmod)
                py_path = forersi_src / f"{tmod.replace('.', '/')}.py"
                if (
                    py_path.is_file()
                    and (parsed := _load_parsed_python_module(py_path)) is not None
                ):
                    extras.append(parsed)
    for mod in (*extras, *modules):
        strings.update(mod.string_symbols)
        class_tools.update(mod.class_tool_names)
    return strings, class_tools


def _trace_fn_prompt_bindings(
    *,
    fn_rec: _FunctionRecord,
    mod: _ParsedPythonModule,
    strings: Mapping[str, str],
    class_tools: Mapping[str, str],
    step_to_template: Mapping[str, tuple[str, str]],
    template_to_role: Mapping[str, str],
    role_by_prefix: Mapping[str, str],
    continuity_by_role: Mapping[str, ConversationContinuityKind],
) -> list[PromptCallSiteBinding]:
    """Single-pass block Dict-SSA evaluator for one function containing prompt render calls."""
    dict_env: dict[str, dict[str, ast.expr]] = {}
    step_dict_envs: dict[str, dict[str, dict[str, ast.expr]]] = {}
    scalar_env: dict[str, ast.expr] = {}
    found: list[PromptCallSiteBinding] = []

    def _extract_helper_dict_keys(call_expr: ast.Call) -> dict[str, ast.expr] | None:
        h_qual: str | None = None
        if (
            isinstance(call_expr.func, ast.Attribute)
            and isinstance(call_expr.func.value, ast.Name)
            and call_expr.func.value.id == "self"
            and fn_rec.class_name
        ):
            h_qual = f"{fn_rec.class_name}.{call_expr.func.attr}"
        elif isinstance(call_expr.func, ast.Name):
            h_qual = call_expr.func.id
        h_fn = mod.fn_by_qual.get(h_qual or "")
        if h_fn is None:
            return None
        h_out: dict[str, ast.expr] = {}
        for h_node in ast.walk(h_fn.ast_node):
            if isinstance(h_node, ast.Dict):
                for hk, hv in zip(h_node.keys, h_node.values, strict=False):
                    if (
                        isinstance(hk, ast.Constant)
                        and isinstance(hk.value, str)
                        and hv is not None
                    ):
                        h_out.setdefault(hk.value, hv)
            elif (
                isinstance(h_node, ast.Assign)
                and h_node.value is not None
                and len(h_node.targets) == 1
                and isinstance(h_node.targets[0], ast.Subscript)
                and isinstance(h_node.targets[0].slice, ast.Constant)
                and isinstance(h_node.targets[0].slice.value, str)
            ):
                h_out.setdefault(h_node.targets[0].slice.value, h_node.value)
        return h_out or None

    def _eval_dict(
        expr: ast.expr, active_env: Mapping[str, Mapping[str, ast.expr]] | None = None
    ) -> dict[str, ast.expr] | None:
        env_ref = dict_env if active_env is None else active_env
        if isinstance(expr, ast.Dict):
            out: dict[str, ast.expr] = {}
            for k, v in zip(expr.keys, expr.values, strict=False):
                if k is None and isinstance(v, ast.Name) and v.id in env_ref:
                    out.update(env_ref[v.id])
                elif k is None and isinstance(v, ast.Call):
                    if (hd := _extract_helper_dict_keys(v)) is not None:
                        out.update(hd)
                elif isinstance(k, ast.Constant) and isinstance(k.value, str) and v is not None:
                    out[k.value] = v
            return out
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "dict"
        ):
            out = {}
            if expr.args and isinstance(expr.args[0], ast.Name) and expr.args[0].id in env_ref:
                out.update(env_ref[expr.args[0].id])
            for kw in expr.keywords:
                if kw.arg:
                    out[kw.arg] = kw.value
            return out
        if isinstance(expr, ast.Call):
            return _extract_helper_dict_keys(expr)
        if isinstance(expr, ast.Name) and expr.id in env_ref:
            return dict(env_ref[expr.id])
        return None

    def _resolve_str(expr: ast.expr | None) -> str | None:
        if expr is None:
            return None
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name):
            if expr.id in strings:
                return strings[expr.id]
            if expr.id in scalar_env and scalar_env[expr.id] is not expr:
                return _resolve_str(scalar_env[expr.id])
        if isinstance(expr, ast.Attribute):
            if expr.attr == "tool_name" and isinstance(expr.value, ast.Name):
                return class_tools.get(expr.value.id)
            if expr.attr in strings:
                return strings[expr.attr]
        return None

    def _resolve_step_tok(expr: ast.expr | None) -> str | None:
        if expr is None:
            return None
        if (s := _resolve_str(expr)) is not None:
            return s
        if isinstance(expr, ast.Attribute):
            if expr.attr == "value" and isinstance(expr.value, ast.Attribute):
                return expr.value.attr
            return expr.attr
        return None

    def _eval_val(expr: ast.expr, *, active_step: str | None = None) -> Any:
        if isinstance(expr, ast.IfExp) and active_step is not None:
            t_low = ast.unparse(expr.test).lower()
            step_short = active_step.split(".")[-1].lower()
            if "==" in t_low:
                branch = expr.body if step_short in t_low else expr.orelse
                return _eval_val(branch, active_step=active_step)
        if isinstance(expr, ast.Constant):
            return expr.value
        if (s := _resolve_str(expr)) is not None:
            return s
        if isinstance(expr, ast.Name) and expr.id in scalar_env and scalar_env[expr.id] is not expr:
            return _eval_val(scalar_env[expr.id], active_step=active_step)
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            items = [_eval_val(e, active_step=active_step) for e in expr.elts[:6]]
            return items if all(x is not PydanticUndefined for x in items) else PydanticUndefined
        return PydanticUndefined

    def _emit_binding(
        *,
        tpl_name: str,
        role_hint: str | None,
        step_name: str | None,
        ctx_exprs: Mapping[str, ast.expr],
        lineno: int,
    ) -> None:
        prefix = tpl_name.split("/", 1)[0] if "/" in tpl_name else ""
        resolved_role = (
            template_to_role.get(tpl_name)
            or (role_by_prefix.get(role_hint.lower()) if role_hint else None)
            or role_by_prefix.get(prefix)
            or role_hint
            or prefix
            or "default"
        )
        continuity = continuity_by_role.get(resolved_role, "continuous_session_resident")

        literals: dict[str, Any] = {}
        neg_latches: dict[str, str] = {}
        sticky: list[str] = []
        for k, v_expr in ctx_exprs.items():
            val = _eval_val(v_expr, active_step=step_name)
            if val is not PydanticUndefined:
                literals[k] = val
            for sub in ast.walk(v_expr):
                if (
                    isinstance(sub, ast.UnaryOp)
                    and isinstance(sub.op, ast.Not)
                    and isinstance(sub.operand, ast.Attribute)
                ):
                    neg_latches[k] = sub.operand.attr
                    break
            if _is_sticky_true_expr(k, v_expr, continuity):
                sticky.append(k)

        found.append(
            PromptCallSiteBinding(
                template_name=tpl_name,
                role_name=resolved_role,
                caller_qualname=fn_rec.qualname,
                source_location=f"{mod.display_path}:{lineno}",
                step_name=step_name,
                passed_keys=tuple(sorted(ctx_exprs)),
                literal_overrides=literals,
                negated_latch_guards=neg_latches,
                sticky_true_booleans=tuple(sorted(sticky)),
            )
        )

    def _scan_expr_for_render_calls(node: ast.AST) -> None:
        for sub in ast.iter_child_nodes(node):
            if isinstance(
                sub, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)
            ):
                continue
            if isinstance(sub, ast.Call):
                _check_render_call(sub)
            _scan_expr_for_render_calls(sub)

    def _check_render_call(call: ast.Call) -> None:
        fname = (
            call.func.attr
            if isinstance(call.func, ast.Attribute)
            else (call.func.id if isinstance(call.func, ast.Name) else "")
        )
        if fname not in {
            "render_role_prompt",
            "render_prompt",
            "render_worker_prompt",
            "render_prompt_from_dirs",
            "run_step",
        }:
            return

        tpl_name: str | None = None
        role_hint: str | None = None
        step_name: str | None = None
        ctx_exprs: dict[str, ast.expr] = {}
        dynamic_ctx_var: str | None = None

        if fname == "run_step":
            step_kw = next((kw.value for kw in call.keywords if kw.arg == "step"), None)
            step_arg = (
                step_kw if step_kw is not None else (call.args[1] if len(call.args) >= 2 else None)
            )
            tok = _resolve_step_tok(step_arg)
            if tok:
                step_name = tok
                lookup = step_to_template.get(tok) or step_to_template.get(tok.lower())
                if lookup is not None:
                    tpl_name, role_hint = lookup
            for kw in call.keywords:
                if kw.arg in ("template", "template_name") and tpl_name is None:
                    tpl_name = _resolve_str(kw.value)
                elif kw.arg in ("prompt_vars", "template_vars", "extra_vars", "context"):
                    if (d := _eval_dict(kw.value)) is not None:
                        ctx_exprs.update(d)
                elif kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id in dict_env:
                    ctx_exprs.update(dict_env[kw.value.id])
        else:
            args_str = [_resolve_str(a) for a in call.args[:3]]
            j2_idx = next(
                (idx for idx, s in enumerate(args_str[:2]) if s and s.endswith(".j2")), None
            )
            if j2_idx is not None:
                tpl_name = args_str[j2_idx]
                if fname == "render_role_prompt" and j2_idx == 1:
                    role_hint = args_str[0]
                ctx_idx = 2 if fname == "render_prompt_from_dirs" else j2_idx + 1
                if len(call.args) > ctx_idx:
                    ctx_arg = call.args[ctx_idx]
                    if isinstance(ctx_arg, ast.Name):
                        dynamic_ctx_var = ctx_arg.id
                    if (d := _eval_dict(ctx_arg)) is not None:
                        ctx_exprs.update(d)
            elif call.args:
                tpl_name = args_str[0]
                if len(call.args) >= 2:
                    ctx_arg1 = call.args[1]
                    if isinstance(ctx_arg1, ast.Name):
                        dynamic_ctx_var = ctx_arg1.id
                    if (d := _eval_dict(ctx_arg1)) is not None:
                        ctx_exprs.update(d)

            for kw in call.keywords:
                if kw.arg in ("template", "template_name") and tpl_name is None:
                    tpl_name = _resolve_str(kw.value)
                elif kw.arg in ("role", "role_name") and role_hint is None:
                    role_hint = _resolve_str(kw.value)
                elif kw.arg in ("context", "variables", "prompt_vars", "extra_vars"):
                    if isinstance(kw.value, ast.Name):
                        dynamic_ctx_var = kw.value.id
                    if (d := _eval_dict(kw.value)) is not None:
                        ctx_exprs.update(d)
                elif kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id in dict_env:
                    ctx_exprs.update(dict_env[kw.value.id])
                elif kw.arg and kw.arg not in (
                    "prompts_dirs",
                    "search_dirs",
                    "agent",
                    "exploration_id",
                ):
                    ctx_exprs[kw.arg] = kw.value

        # Handle dynamic `render_role_prompt(template_param, ctx)` after `if slot.state == Step.X:` branches
        if (not tpl_name or not tpl_name.endswith(".j2")) and dynamic_ctx_var and step_dict_envs:
            for st_tok, st_env in step_dict_envs.items():
                lookup = step_to_template.get(st_tok) or step_to_template.get(st_tok.lower())
                if lookup is not None and dynamic_ctx_var in st_env:
                    st_tpl, st_role = lookup
                    _emit_binding(
                        tpl_name=st_tpl,
                        role_hint=st_role,
                        step_name=st_tok,
                        ctx_exprs=st_env[dynamic_ctx_var],
                        lineno=call.lineno,
                    )
            return

        if not tpl_name or not tpl_name.endswith(".j2"):
            return
        _emit_binding(
            tpl_name=tpl_name,
            role_hint=role_hint,
            step_name=step_name,
            ctx_exprs=ctx_exprs,
            lineno=call.lineno,
        )

    def _walk_stmts(stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                val = stmt.value
                targets = (
                    stmt.targets
                    if isinstance(stmt, ast.Assign)
                    else ([stmt.target] if val is not None else [])
                )
                if val is not None:
                    if isinstance(val, ast.Call):
                        _check_render_call(val)
                    _scan_expr_for_render_calls(val)
                    d_val = _eval_dict(val)
                    for tgt in targets:
                        if isinstance(tgt, ast.Name):
                            if d_val is not None:
                                dict_env[tgt.id] = d_val
                            else:
                                scalar_env[tgt.id] = val
                        elif (
                            isinstance(tgt, ast.Subscript)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id in dict_env
                            and isinstance(tgt.slice, ast.Constant)
                            and isinstance(tgt.slice.value, str)
                        ):
                            dict_env[tgt.value.id][tgt.slice.value] = val
            elif (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "update"
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id in dict_env
            ):
                target_d = dict_env[stmt.value.func.value.id]
                if stmt.value.args and (upd := _eval_dict(stmt.value.args[0])) is not None:
                    target_d.update(upd)
                for kw in stmt.value.keywords:
                    if kw.arg:
                        target_d[kw.arg] = kw.value
            elif isinstance(stmt, ast.If):
                _scan_expr_for_render_calls(stmt.test)
                matched_branch_steps: list[str] = []
                for sub_n in ast.walk(stmt.test):
                    if isinstance(sub_n, ast.Attribute) and (
                        sub_n.attr in step_to_template or sub_n.attr.lower() in step_to_template
                    ):
                        matched_branch_steps.append(sub_n.attr)
                snap = {k: dict(v) for k, v in dict_env.items()}
                _walk_stmts(stmt.body)
                body_snap = {k: dict(v) for k, v in dict_env.items()}
                for bst in matched_branch_steps:
                    step_dict_envs[bst] = {k: dict(v) for k, v in body_snap.items()}
                dict_env.clear()
                dict_env.update({k: dict(v) for k, v in snap.items()})
                _walk_stmts(stmt.orelse)
                for k, b_map in body_snap.items():
                    dict_env.setdefault(k, {}).update(b_map)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _walk_stmts(stmt.body)
            elif isinstance(stmt, ast.Try):
                _walk_stmts(stmt.body)
                for h in stmt.handlers:
                    _walk_stmts(h.body)
                _walk_stmts(stmt.orelse)
                _walk_stmts(stmt.finalbody)
            else:
                if isinstance(stmt, (ast.Expr, ast.Return)) and stmt.value is not None:
                    if isinstance(stmt.value, ast.Call):
                        _check_render_call(stmt.value)
                    _scan_expr_for_render_calls(stmt.value)

    _walk_stmts(fn_rec.ast_node.body)
    return found


def _is_sticky_true_expr(
    key_name: str,
    expr: ast.expr,
    continuity: ConversationContinuityKind,
) -> bool:
    """Detect Turn 2+ sticky-True flags on continuous roles without watermark rotation."""
    if continuity not in ("continuous_session_resident", "continuous_until_reset_origin"):
        return False
    low_key = key_name.lower()
    if any(tok in low_key for tok in ("first", "initial", "cold", "turn1", "bootstrap")):
        return False
    if isinstance(expr, ast.Constant) and expr.value is True:
        return True
    txt = ast.unparse(expr).lower()
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "bool":
        return any(
            tok in txt
            for tok in ("mature", "retired", "settled", "history", "ledger", "completed", "turn")
        )
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
        if isinstance(expr.ops[0], (ast.Gt, ast.GtE)):
            return any(
                tok in txt for tok in ("turn", "round", "step", "mature", "settled", "count")
            )
        if isinstance(expr.ops[0], ast.NotEq) and "0" in txt:
            return any(tok in txt for tok in ("turn", "round", "mature", "settled"))
    return False


def verify_call_site_template_variables(
    workflow_name: str,
    prompts_dirs: Sequence[Path],
    bindings: Sequence[PromptCallSiteBinding],
    *,
    workflow_injected_keys: frozenset[str] = frozenset(),
    extra_search_dirs: Sequence[Path] = (),
) -> tuple[list[str], list[str]]:
    """Cross-check Jinja2 template top-level free variables against Python call-site `passed_keys`."""
    if not bindings:
        return [], []
    resolved = tuple(
        dict.fromkeys(
            (
                *(Path(p).resolve() for p in prompts_dirs if Path(p).is_dir()),
                *(Path(p).resolve() for p in extra_search_dirs if Path(p).is_dir()),
            )
        )
    )
    if not resolved:
        return [], []
    env = get_cached_prompt_environment(resolved)

    by_tpl: dict[str, list[PromptCallSiteBinding]] = {}
    for b in bindings:
        by_tpl.setdefault(b.template_name, []).append(b)

    violations: list[str] = []
    advisories: list[str] = []
    for tpl_name, tpl_bindings in sorted(by_tpl.items()):
        union_passed = {k for b in tpl_bindings for k in b.passed_keys}
        if not union_passed:
            continue
        trees = collect_template_chain_asts(env, tpl_name)
        if not trees:
            continue

        required_vars, all_loaded_vars = _extract_template_variable_sets(trees)
        known_vars = (
            union_passed
            | _RUNTIME_INJECTED_TEMPLATE_VARS
            | workflow_injected_keys
            | set(env.globals)
        )

        # 1. Any unguarded top-level variable missing from call-site keys -> check typo / violation
        for req_var in sorted(required_vars - known_vars):
            close = difflib.get_close_matches(req_var, sorted(union_passed), n=1, cutoff=0.75)
            locs = ", ".join(b.source_location for b in tpl_bindings[:2])
            if close:
                violations.append(
                    f"[{workflow_name}::{tpl_name}] Template loads unguarded `{{{{ {req_var} }}}}` "
                    f"which is never passed by call site ({locs}); closest passed key is `{close[0]}`."
                )
            else:
                advisories.append(
                    f"[{workflow_name}::{tpl_name}] Template loads unguarded `{req_var}` not seen "
                    f"in static call-site dict ({locs})."
                )

        # 2. Passed key typo check against guarded template variables (`passed_key` unused while close match exists)
        unused_passed = union_passed - all_loaded_vars - _RUNTIME_INJECTED_TEMPLATE_VARS
        unmatched_loaded = all_loaded_vars - known_vars
        for unused in sorted(unused_passed):
            close = difflib.get_close_matches(unused, sorted(unmatched_loaded), n=1, cutoff=0.82)
            if close:
                locs = ", ".join(b.source_location for b in tpl_bindings[:2])
                violations.append(
                    f"[{workflow_name}::{tpl_name}] Call site ({locs}) passes `{unused}`, "
                    f"but template reads `{close[0]}` (key name mismatch)."
                )
    return violations, advisories


def _extract_template_variable_sets(
    trees: Sequence[jnodes.Template],
) -> tuple[set[str], set[str]]:
    """Return `(unguarded_output_vars, all_loaded_vars)` using `jinja2.meta` + guard pruning."""
    unguarded: set[str] = set()
    top_locals: set[str] = set()
    raw_undeclared: set[str] = set().union(*(meta.find_undeclared_variables(t) for t in trees))

    def _targets(target: jnodes.Node, out: set[str]) -> None:
        if isinstance(target, jnodes.Name):
            out.add(target.name)
        elif isinstance(target, jnodes.Tuple):
            for item in target.items:
                _targets(item, out)

    def _walk(node: jnodes.Node, locals_: set[str], guarded: set[str]) -> None:
        if isinstance(node, (jnodes.Macro, jnodes.CondExpr)):
            if isinstance(node, jnodes.Macro):
                locals_.add(node.name)
            return
        if isinstance(node, jnodes.Filter) and node.name in ("default", "d"):
            return
        if isinstance(node, jnodes.Test) and node.name in ("defined", "undefined"):
            return
        if isinstance(node, jnodes.Assign):
            _walk(node.node, locals_, guarded)
            _targets(node.target, locals_)
            return
        if isinstance(node, jnodes.AssignBlock):
            _targets(node.target, locals_)
            for ch in node.body:
                _walk(ch, locals_, guarded)
            return
        if isinstance(node, jnodes.FromImport):
            for imp in node.names:
                locals_.add(imp[1] if isinstance(imp, tuple) else imp)
            return
        if isinstance(node, jnodes.Import):
            locals_.add(node.target)
            return
        if isinstance(node, jnodes.For):
            for_locals = set(locals_)
            _targets(node.target, for_locals)
            for ch in node.body:
                _walk(ch, for_locals, guarded)
            for ch in node.else_:
                _walk(ch, locals_, guarded)
            return
        if isinstance(node, jnodes.If):
            branch_guarded = guarded | {
                n.name for n in node.test.find_all(jnodes.Name) if n.ctx == "load"
            }
            for ch in node.body:
                _walk(ch, locals_, branch_guarded)
            for elif_node in node.elif_:
                _walk(elif_node, locals_, guarded)
            for ch in node.else_:
                _walk(ch, locals_, guarded)
            return
        if isinstance(node, jnodes.Name) and node.ctx == "load":
            if node.name not in locals_ and node.name not in guarded:
                unguarded.add(node.name)
            return
        for ch in node.iter_child_nodes():
            _walk(ch, locals_, guarded)

    for tree in reversed(trees):
        _walk(tree, top_locals, set())
    all_loaded = raw_undeclared - top_locals
    return unguarded & all_loaded, all_loaded


# ---------------------------------------------------------------------------
# 5. State-Latch Read/Write Closure & Guarded-Step Exit-Tool Parity
# ---------------------------------------------------------------------------


def analyze_state_latches(
    *,
    workflow_name: str,
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
    runtime_dep_files: Sequence[Path],
    call_site_bindings: Sequence[PromptCallSiteBinding],
) -> tuple[tuple[LatchClosureFinding, ...], list[str]]:
    """Verify read/write closure for boolean latches on checkpoints, workflows, and drivers."""
    own_modules = _collect_workflow_python_modules(workflow_obj, package_dir)
    dep_modules = [m for p in runtime_dep_files if (m := _load_parsed_python_module(p)) is not None]
    all_modules = tuple({m.path: m for m in (*own_modules, *dep_modules)}.values())

    latches: dict[str, tuple[str, str]] = {}
    ckpt_fn = getattr(type(workflow_obj), "checkpoint_type", None)
    if callable(ckpt_fn):
        with suppress(Exception):
            ckpt_cls = ckpt_fn()
            if isinstance(ckpt_cls, type) and issubclass(ckpt_cls, BaseModel):
                for fname, finfo in ckpt_cls.model_fields.items():
                    if finfo.annotation is bool or str(finfo.annotation) == "bool":
                        latches[fname] = (ckpt_cls.__name__, repr(finfo.default))

    # Also collect boolean latch fields on workflow/driver classes (skipping Pydantic tool args)
    for mod in own_modules:
        for top in mod.tree.body:
            if not isinstance(top, ast.ClassDef):
                continue
            bases = mod.class_bases.get(top.name, ())
            if any(b.endswith(("BaseModel", "Args")) for b in bases) and not top.name.endswith(
                "Checkpoint"
            ):
                continue
            for item in top.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and ast.unparse(item.annotation).strip() == "bool"
                    and isinstance(item.value, ast.Constant)
                    and item.value.value is False
                ):
                    latches.setdefault(item.target.id, (top.name, "False"))
                elif isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    for sub in item.body:
                        if (
                            isinstance(sub, (ast.Assign, ast.AnnAssign))
                            and isinstance(sub.value, ast.Constant)
                            and sub.value.value is False
                        ):
                            tgts = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                            for tgt in tgts:
                                if (
                                    isinstance(tgt, ast.Attribute)
                                    and isinstance(tgt.value, ast.Name)
                                    and tgt.value.id == "self"
                                ):
                                    latches.setdefault(tgt.attr, (top.name, "False"))

    if not latches:
        return (), []

    known_steps: dict[str, str] = {}
    step_exit_tools: dict[str, tuple[str, ...]] = {}
    for graph in discover_workflow_state_graphs(
        type(workflow_obj), package_dir, workflow_obj=workflow_obj
    ):
        for st, spec in graph.specs.items():
            short = str(st).split(".")[-1].lower()
            known_steps[short] = str(st)
            step_exit_tools[str(st)] = tuple(spec.exit_tools)

    reads: dict[str, list[str]] = {k: [] for k in latches}
    writes: dict[str, list[str]] = {k: [] for k in latches}
    router_guarded_steps: dict[str, set[str]] = {k: set() for k in latches}

    def _walk_latch(cur: ast.AST, display_path: str) -> None:
        for ch in ast.iter_child_nodes(cur):
            if isinstance(ch, (ast.Assign, ast.AnnAssign)):
                val = ch.value
                if not (isinstance(val, ast.Constant) and val.value is False):
                    tgts = (
                        ch.targets
                        if isinstance(ch, ast.Assign)
                        else ([ch.target] if val is not None else [])
                    )
                    for tgt in tgts:
                        if isinstance(tgt, ast.Attribute) and tgt.attr in latches:
                            writes[tgt.attr].append(f"{display_path}:{ch.lineno}")
            elif isinstance(ch, ast.Call):
                if (
                    isinstance(ch.func, ast.Name)
                    and ch.func.id == "setattr"
                    and len(ch.args) >= 3
                    and isinstance(ch.args[1], ast.Constant)
                    and ch.args[1].value in latches
                    and not (isinstance(ch.args[2], ast.Constant) and ch.args[2].value is False)
                ):
                    writes[str(ch.args[1].value)].append(f"{display_path}:{ch.lineno}")
                for kw in ch.keywords:
                    if kw.arg in latches and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is False
                    ):
                        writes[kw.arg].append(f"{display_path}:{ch.lineno}")
                    elif kw.arg == "update" and isinstance(kw.value, ast.Dict):
                        for dk, dv in zip(kw.value.keys, kw.value.values, strict=False):
                            if (
                                isinstance(dk, ast.Constant)
                                and dk.value in latches
                                and dv is not None
                                and not (isinstance(dv, ast.Constant) and dv.value is False)
                            ):
                                writes[str(dk.value)].append(f"{display_path}:{ch.lineno}")
            elif (
                isinstance(ch, ast.Attribute)
                and isinstance(ch.ctx, ast.Load)
                and ch.attr in latches
            ):
                reads[ch.attr].append(f"{display_path}:{ch.lineno}")
            elif isinstance(ch, ast.If) and known_steps:
                neg_attrs = [
                    sub.operand.attr
                    for sub in ast.walk(ch.test)
                    if isinstance(sub, ast.UnaryOp)
                    and isinstance(sub.op, ast.Not)
                    and isinstance(sub.operand, ast.Attribute)
                    and sub.operand.attr in latches
                ]
                if neg_attrs:
                    t_low = ast.unparse(ch.test).lower()
                    matched_steps = [c for tok, c in known_steps.items() if tok in t_low]
                    if matched_steps:
                        b_low = "\n".join(ast.unparse(s) for s in ch.body).lower()
                        if any(
                            tok in b_low for tok, c in known_steps.items() if c not in matched_steps
                        ):
                            for ln in neg_attrs:
                                router_guarded_steps[ln].update(matched_steps)
            _walk_latch(ch, display_path)

    for mod in all_modules:
        _walk_latch(mod.tree, mod.display_path)

    findings: list[LatchClosureFinding] = []
    violations: list[str] = []
    for fname, (owner, def_repr) in sorted(latches.items()):
        r_locs = tuple(dict.fromkeys(reads[fname]))
        w_locs = tuple(dict.fromkeys(writes[fname]))
        if r_locs and not w_locs:
            detail = (
                f"`{owner}.{fname}` (default `{def_repr}`) is read at "
                f"{', '.join(r_locs[:3])} but never written to a non-False value."
            )
            findings.append(
                LatchClosureFinding(
                    owner, fname, def_repr, r_locs, w_locs, "dead_unwritten_guard", detail
                )
            )
            violations.append(f"[{workflow_name}::latch] Unwritten guard latch: {detail}")
            continue

        prompt_steps = {
            known_steps.get(b.step_name.split(".")[-1].lower(), b.step_name)
            for b in call_site_bindings
            if b.step_name and fname in b.negated_latch_guards.values()
        }
        overlap_steps = prompt_steps & router_guarded_steps[fname]
        gap_detail: str | None = None
        for st in sorted(overlap_steps):
            exits = step_exit_tools.get(st, ())
            if exits and not _any_tool_writes_latch(exits, fname, all_modules):
                gap_detail = (
                    f"Step `{st}` prompt and post-step router both branch on `not {fname}`, "
                    f"but step exit tools `{list(exits)}` never set `{fname} = True`."
                )
                break
        if gap_detail:
            findings.append(
                LatchClosureFinding(
                    owner, fname, def_repr, r_locs, w_locs, "guarded_step_write_gap", gap_detail
                )
            )
            violations.append(f"[{workflow_name}::latch] Guarded-step write gap: {gap_detail}")
        elif w_locs and not r_locs:
            findings.append(
                LatchClosureFinding(
                    owner,
                    fname,
                    def_repr,
                    r_locs,
                    w_locs,
                    "write_only",
                    f"Written at {', '.join(w_locs[:2])} without local boolean reads.",
                )
            )
        elif r_locs and w_locs:
            findings.append(
                LatchClosureFinding(
                    owner,
                    fname,
                    def_repr,
                    r_locs,
                    w_locs,
                    "closed",
                    f"Read at {r_locs[0]}; written at {w_locs[0]}.",
                )
            )
    return tuple(findings), violations


def _any_tool_writes_latch(
    tool_names: Sequence[str],
    latch_name: str,
    modules: Sequence[_ParsedPythonModule],
) -> bool:
    targets = set(tool_names)
    for mod in modules:
        for fn_rec in mod.functions:
            if (
                fn_rec.func_name in targets or any(t in fn_rec.func_name for t in targets)
            ) and latch_name in ast.unparse(fn_rec.ast_node):
                return True
    return False


# ---------------------------------------------------------------------------
# 6. Slot-Capacity Pure Function Finite-Domain Boundary Valuation
# ---------------------------------------------------------------------------


def probe_capacity_functions(
    *,
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
    runtime_dep_files: Sequence[Path],
) -> tuple[CapacityBoundaryProfile, ...]:
    """Discover pure slot-capacity functions and evaluate their boundary input grid."""
    own_modules = _collect_workflow_python_modules(workflow_obj, package_dir)
    dep_modules = [
        m
        for p in runtime_dep_files
        if "pool" in p.name or "slot" in p.name or "workgroup" in p.name
        if (m := _load_parsed_python_module(p)) is not None
    ]
    profiles: list[CapacityBoundaryProfile] = []
    seen_fns: set[str] = set()

    for mod in (*own_modules, *dep_modules):
        for top in mod.tree.body:
            if not isinstance(top, ast.FunctionDef):
                continue
            low = top.name.lower()
            ret_ann = ast.unparse(top.returns).strip() if top.returns is not None else ""
            param_names = [a.arg.lower() for a in (*top.args.args, *top.args.kwonlyargs)]
            has_slot_param = any(
                any(k in pn for k in ("slot", "worker", "parallel", "concurrency", "capacity"))
                for pn in param_names
            )
            name_matches = any(
                k in low for k in ("slot", "capacity", "concurrency", "explorer", "worker")
            ) and any(k in low for k in ("compute", "target", "desired", "active", "max"))
            if not (
                name_matches or (ret_ann == "int" and has_slot_param and len(param_names) >= 2)
            ):
                continue
            if top.name in seen_fns:
                continue
            fn_obj = _load_callable_from_module(mod, top.name)
            if fn_obj is None:
                continue
            rows = _eval_capacity_grid(fn_obj)
            if rows:
                seen_fns.add(top.name)
                profiles.append(
                    CapacityBoundaryProfile(
                        function_name=top.name,
                        source_location=f"{mod.display_path}:{top.lineno}",
                        rows=rows,
                    )
                )
    return tuple(profiles)


def _load_callable_from_module(mod: _ParsedPythonModule, fn_name: str) -> Callable[..., Any] | None:
    with suppress(Exception):
        if mod.module_name.startswith("forersi."):
            imported = __import__(mod.module_name, fromlist=[fn_name])
            cand = getattr(imported, fn_name, None)
            if callable(cand):
                return cand
        spec = importlib.util.spec_from_file_location(f"_check_cap_{mod.path.stem}", mod.path)
        if spec and spec.loader:
            tmp_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tmp_mod)
            cand = getattr(tmp_mod, fn_name, None)
            if callable(cand):
                return cand
    return None


def _eval_capacity_grid(fn_obj: Callable[..., Any]) -> tuple[CapacityBoundaryRow, ...]:
    try:
        sig = inspect.signature(fn_obj)
    except (TypeError, ValueError):
        return ()
    params = list(sig.parameters.values())
    if not params:
        return ()
    allowed_ann = {"int", "bool", "float", "int | None", "Optional[int]"}
    for p in params:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            return ()
        ann = (
            p.annotation
            if isinstance(p.annotation, str)
            else getattr(p.annotation, "__name__", str(p.annotation))
        ).strip()
        if p.annotation is not inspect.Parameter.empty and ann not in allowed_ann:
            return ()

    scenarios = (
        (
            "cold_start",
            {
                "max": 4,
                "units": 2,
                "pend": 4,
                "queued": 0,
                "prog": 0,
                "ready": False,
                "study": False,
                "idle": False,
                "elas": True,
            },
        ),
        (
            "single_unit_first_wave",
            {
                "max": 2,
                "units": 1,
                "pend": 2,
                "queued": 0,
                "prog": 0,
                "ready": True,
                "study": False,
                "idle": False,
                "elas": True,
            },
        ),
        (
            "mid_run_peers_finished",
            {
                "max": 4,
                "units": 2,
                "pend": 1,
                "queued": 0,
                "prog": 0,
                "ready": True,
                "study": False,
                "idle": False,
                "elas": True,
            },
        ),
        (
            "steady_state_nominal",
            {
                "max": 4,
                "units": 2,
                "pend": 4,
                "queued": 0,
                "prog": 1,
                "ready": True,
                "study": False,
                "idle": False,
                "elas": True,
            },
        ),
    )
    rows: list[CapacityBoundaryRow] = []
    for label, vals in scenarios:
        kwargs: dict[str, Any] = {}
        for p in params:
            n = p.name.lower()
            is_bool = p.annotation in (bool, "bool") or isinstance(p.default, bool)
            if is_bool:
                if "ready" in n or "foundation" in n:
                    kwargs[p.name] = vals["ready"]
                elif "study_in_progress" in n or "blocking" in n or "lock" in n:
                    kwargs[p.name] = vals["study"]
                elif "idle" in n or "stop" in n or "drain" in n:
                    kwargs[p.name] = vals["idle"]
                else:
                    kwargs[p.name] = vals["elas"]
            elif "unit" in n or "gpu" in n or "device" in n:
                kwargs[p.name] = vals["units"]
            elif any(
                k in n
                for k in ("max", "cap", "limit", "configured", "authorized", "parallel", "workers")
            ):
                kwargs[p.name] = vals["max"]
            elif "queued" in n:
                kwargs[p.name] = vals["queued"]
            elif any(
                k in n
                for k in ("pending", "ready", "backlog", "todo", "cand", "track", "direction")
            ):
                kwargs[p.name] = vals["pend"]
            elif "study" in n:
                kwargs[p.name] = 0
            elif any(
                k in n
                for k in ("progress", "running", "inflight", "in_flight", "active", "busy", "bound")
            ):
                kwargs[p.name] = vals["prog"]
            elif p.default is not inspect.Parameter.empty:
                kwargs[p.name] = p.default
            else:
                kwargs[p.name] = 1
        try:
            res = fn_obj(**kwargs)
        except Exception:
            return ()
        if not isinstance(res, int) or isinstance(res, bool):
            return ()
        kind: CapacityFindingKind = "nominal"
        detail = f"Returns `{res}` active slots."
        if label == "mid_run_peers_finished" and res <= 1 and vals["max"] >= 4:
            kind = "mid_run_peer_collapse"
            detail = (
                f"With max_slots=4 and in_progress=0, active slots drop to `{res}` "
                "(single remaining pending item starves parallelism)."
            )
        elif label == "single_unit_first_wave" and res <= 1 and vals["max"] >= 2:
            kind = "mid_run_peer_collapse"
            detail = (
                f"With max_slots=2 and units=1 (queued=0, in_flight=0), returns `{res}` "
                "(zero lookahead double-buffering bubble on single unit)."
            )
        elif res > vals["max"]:
            kind = "exceeds_configured_max"
            detail = f"Returned `{res}` > configured max `{vals['max']}`."
        elif label in ("cold_start", "steady_state_nominal") and res == 0:
            kind = "idle_starvation"
            detail = f"`{label}` returned `0` active slots (deadlock)."
        inputs_repr = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
        rows.append(CapacityBoundaryRow(label, inputs_repr, res, kind, detail))
    return tuple(rows)


# ---------------------------------------------------------------------------
# 7. Cross-Function `async def` Event-Loop Blocking Call-Graph Audit
# ---------------------------------------------------------------------------


def analyze_async_blocking_chains(
    *,
    workflow_name: str,
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
    runtime_dep_files: Sequence[Path],
) -> tuple[tuple[AsyncBlockingChain, ...], list[str], list[str]]:
    """Trace `async def` -> sync helper chains for unoffloaded blocking subprocess/I/O calls."""
    own_modules = _collect_workflow_python_modules(workflow_obj, package_dir)
    own_paths = {m.path for m in own_modules}
    dep_modules = [
        m
        for p in runtime_dep_files
        if p not in own_paths and (m := _load_parsed_python_module(p)) is not None
    ]
    all_modules = (*own_modules, *dep_modules)
    mod_by_name = {m.module_name: m for m in all_modules}

    global_fns: dict[str, tuple[_ParsedPythonModule, _FunctionRecord]] = {}
    for m in all_modules:
        for fn in m.functions:
            global_fns[f"{m.module_name}.{fn.qualname}"] = (m, fn)

    def _resolve_target(
        caller_mod: _ParsedPythonModule,
        caller_fn: _FunctionRecord,
        edge: _CallEdge,
    ) -> tuple[_ParsedPythonModule, _FunctionRecord] | None:
        if edge.kind == "name":
            name = str(edge.target)
            if name in caller_mod.fn_by_qual:
                return caller_mod, caller_mod.fn_by_qual[name]
            if name in caller_mod.imports:
                tmod, tsym = caller_mod.imports[name]
                key = f"{tmod}.{tsym or name}"
                if key in global_fns:
                    return global_fns[key]
        elif edge.kind == "self":
            cls_name, m_name = edge.target
            q = f"{cls_name}.{m_name}"
            if q in caller_mod.fn_by_qual:
                return caller_mod, caller_mod.fn_by_qual[q]
            for base in caller_mod.class_bases.get(cls_name, ()):
                short_b = base.rsplit(".", 1)[-1]
                if f"{short_b}.{m_name}" in caller_mod.fn_by_qual:
                    return caller_mod, caller_mod.fn_by_qual[f"{short_b}.{m_name}"]
                if short_b in caller_mod.imports:
                    tmod, tsym = caller_mod.imports[short_b]
                    key = f"{tmod}.{tsym or short_b}.{m_name}"
                    if key in global_fns:
                        return global_fns[key]
        elif edge.kind == "attr":
            base_id, attr = edge.target
            if base_id in caller_mod.imports:
                tmod, tsym = caller_mod.imports[base_id]
                if tsym is None and f"{tmod}.{attr}" in global_fns:
                    return global_fns[f"{tmod}.{attr}"]
                if tsym and f"{tmod}.{tsym}.{attr}" in global_fns:
                    return global_fns[f"{tmod}.{tsym}.{attr}"]
            t_cls = caller_fn.self_attr_types.get(base_id) or (
                caller_mod.class_attr_types.get(caller_fn.class_name or "", {}).get(base_id)
            )
            if t_cls:
                short_c = t_cls.rsplit(".", 1)[-1]
                if f"{short_c}.{attr}" in caller_mod.fn_by_qual:
                    return caller_mod, caller_mod.fn_by_qual[f"{short_c}.{attr}"]
                if short_c in caller_mod.imports:
                    tmod, tsym = caller_mod.imports[short_c]
                    if f"{tmod}.{tsym or short_c}.{attr}" in global_fns:
                        return global_fns[f"{tmod}.{tsym or short_c}.{attr}"]
            _ = mod_by_name
        return None

    chains: list[AsyncBlockingChain] = []
    seen_sigs: set[tuple[str, str, str]] = set()

    for entry_mod in own_modules:
        for entry_fn in entry_mod.functions:
            if not entry_fn.is_async:
                continue
            if any(
                tok in entry_fn.func_name.lower()
                for tok in (
                    "cleanup",
                    "teardown",
                    "shutdown",
                    "terminate",
                    "close",
                    "abort",
                    "rollback",
                )
            ):
                continue
            entry_loc = f"{entry_mod.display_path}:{entry_fn.lineno}"
            queue: deque[
                tuple[
                    _ParsedPythonModule,
                    _FunctionRecord,
                    tuple[str, ...],
                    bool,
                    int,
                    frozenset[str],
                ]
            ] = deque(
                [
                    (
                        entry_mod,
                        entry_fn,
                        (f"{entry_fn.qualname} ({entry_loc})",),
                        False,
                        0,
                        entry_fn.offloaded_targets,
                    )
                ]
            )
            visited = {(entry_mod.module_name, entry_fn.qualname)}

            while queue:
                cur_mod, cur_fn, trail, loop_so_far, depth, offloaded_so_far = queue.popleft()
                for edge in cur_fn.call_edges:
                    in_loop = loop_so_far or edge.in_loop
                    sink_loc = f"{cur_mod.display_path}:{edge.lineno}"
                    if edge.kind in ("sink_s1", "sink_s2"):
                        sink_name = str(edge.target)
                        if edge.kind == "sink_s2" and not in_loop:
                            continue
                        is_runtime_ws_helper = (
                            cur_mod.path not in own_paths
                            and cur_mod.path.name in ("workspace_provisioning.py", "host_pulse.py")
                            and not any("telemetry_header.py" in step for step in trail)
                        )
                        sev = (
                            "violation"
                            if (edge.kind == "sink_s1" and not is_runtime_ws_helper)
                            else "advisory"
                        )
                        sig = (entry_fn.qualname, sink_name, sink_loc)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            chains.append(
                                AsyncBlockingChain(
                                    entry_async_fn=entry_fn.qualname,
                                    entry_location=entry_loc,
                                    sink_call=sink_name,
                                    sink_location=sink_loc,
                                    call_chain=(*trail, f"{sink_name} ({sink_loc})"),
                                    loop_amplified=in_loop,
                                    severity=sev,
                                )
                            )
                        continue
                    if depth >= 4:
                        continue
                    resolved = _resolve_target(cur_mod, cur_fn, edge)
                    if resolved is None:
                        continue
                    nxt_mod, nxt_fn = resolved
                    if nxt_fn.func_name in offloaded_so_far:
                        continue
                    if any(
                        tok in nxt_fn.func_name.lower()
                        for tok in ("cleanup", "teardown", "shutdown", "kill", "rollback")
                    ):
                        continue
                    v_key = (nxt_mod.module_name, nxt_fn.qualname)
                    if v_key not in visited:
                        visited.add(v_key)
                        step_lbl = f"{nxt_fn.qualname} ({cur_mod.display_path}:{edge.lineno})"
                        queue.append(
                            (
                                nxt_mod,
                                nxt_fn,
                                (*trail, step_lbl),
                                in_loop,
                                depth + 1,
                                offloaded_so_far | nxt_fn.offloaded_targets,
                            )
                        )

    dedup_chains: list[AsyncBlockingChain] = []
    best_advisory_by_sink: dict[tuple[str, str], AsyncBlockingChain] = {}
    for ch in chains:
        if ch.severity == "violation":
            dedup_chains.append(ch)
        else:
            s_key = (ch.sink_call, ch.sink_location)
            prev = best_advisory_by_sink.get(s_key)
            if prev is None or len(ch.call_chain) < len(prev.call_chain):
                best_advisory_by_sink[s_key] = ch
    dedup_chains.extend(best_advisory_by_sink.values())

    violations: list[str] = []
    advisories: list[str] = []
    for ch in dedup_chains:
        loop_note = " inside loop (O(N) stall)" if ch.loop_amplified else ""
        msg = (
            f"[{workflow_name}::async-blocking] `{ch.entry_async_fn}` ({ch.entry_location}) "
            f"reaches synchronous `{ch.sink_call}`{loop_note} without `asyncio.to_thread`: "
            + " -> ".join(ch.call_chain)
        )
        if ch.severity == "violation":
            violations.append(msg)
        else:
            advisories.append(msg)
    return tuple(dedup_chains), violations, advisories


# ---------------------------------------------------------------------------
# 8. First-Party Import Closure, Lifecycle Entrypoints & Wakeup Matrix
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
            ) or (
                "bootstrap" in low
                or "cold_start" in low
                or "init_session" in low
                or "foundation" in low
            ):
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
    uncond_sites: list[str] = []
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
            for ln in fn.unconditional_loop_reset_lines:
                uncond_sites.append(f"{mod.display_path}:{ln}")
            for ln in fn.rotation_lines:
                rot_sites.append(f"{mod.display_path}:{ln}")

    resets = tuple(dict.fromkeys(reset_sites))
    rots = tuple(dict.fromkeys(rot_sites))
    if uncond_sites:
        return "unconditional_per_turn_reset", resets, rots
    if rots:
        return "continuous_with_watermark_rotation", resets, rots
    if resets:
        return "continuous_until_reset_origin", resets, rots
    if not role_tools and "subagent" in type(agent_instance).__name__.lower():
        return "ephemeral_subagent", (), ()
    return "continuous_session_resident", (), ()


def extract_lifecycle_and_wakeups(
    units: Sequence[WorkflowIntrospectionUnit],
) -> tuple[tuple[RoleLifecycleSummary, ...], tuple[WakeupSubscriptionFact, ...]]:
    """Extract compact `RoleLifecycleSummary` and `WakeupSubscriptionFact` tables across `units`."""
    lifecycles: list[RoleLifecycleSummary] = []
    wakeups: list[WakeupSubscriptionFact] = []

    for unit in units:
        modules = _collect_workflow_python_modules(unit.workflow_obj, unit.package_dir)
        cadences = _extract_cadence_parameters(modules)
        unit_wakes = _extract_unit_wakeups(
            unit.scope_name,
            tuple(unit.role_instances),
            modules,
        )
        wakeups.extend(unit_wakes)

        for role_name, agent in unit.role_instances.items():
            ctrl_id = f"{unit.scope_name}::{role_name}"
            role_tools = set(unit.role_schemas.get(role_name, ()))
            if unit.is_companion:
                cont_kind: ConversationContinuityKind = "per_invocation_blind_reset"
                resets, rots = (), ()
                driver = f"companion_subworkflow({unit.scope_name})"
            else:
                cont_kind, resets, rots = infer_role_continuity_policy(
                    workflow_obj=unit.workflow_obj,
                    package_dir=unit.package_dir,
                    role_name=role_name,
                    agent_instance=agent,
                    role_tools=role_tools,
                )
                driver = (
                    "workgroup_slot_pool"
                    if any(k in role_name.lower() for k in ("worker", "explorer", "experimenter"))
                    else "single_controller_loop"
                )
            role_low = role_name.lower()
            matched_cad = tuple(
                c
                for c in cadences
                if role_low in c.field_name.lower()
                or role_low in c.owner_model.lower()
                or len(unit.role_instances) == 1
            )
            lifecycles.append(
                RoleLifecycleSummary(
                    controller_id=ctrl_id,
                    scope_name=unit.scope_name,
                    role_name=role_name,
                    agent_class_name=type(agent).__name__,
                    is_companion=unit.is_companion,
                    continuity_kind=cont_kind,
                    reset_call_sites=resets,
                    rotation_call_sites=rots,
                    concurrency_driver=driver,
                    cadence_parameters=matched_cad,
                )
            )
    return tuple(lifecycles), tuple(wakeups)


def _extract_cadence_parameters(
    modules: Sequence[_ParsedPythonModule],
) -> tuple[CadenceParameterFact, ...]:
    facts: list[CadenceParameterFact] = []
    cadence_tokens = (
        "interval",
        "cadence",
        "every",
        "streak",
        "stall",
        "watermark",
        "window",
        "cooldown",
    )
    for mod in modules:
        for top in mod.tree.body:
            if not isinstance(top, ast.ClassDef):
                continue
            for item in top.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and any(t in item.target.id.lower() for t in cadence_tokens)
                    and item.value is not None
                ):
                    def_repr = ast.unparse(item.value)
                    cons = ""
                    if isinstance(item.value, ast.Call) and item.value.keywords:
                        kv = {kw.arg: ast.unparse(kw.value) for kw in item.value.keywords if kw.arg}
                        if "default" in kv:
                            def_repr = kv.pop("default")
                        cons = ", ".join(f"{k}={v}" for k, v in kv.items())
                    facts.append(
                        CadenceParameterFact(
                            owner_model=top.name,
                            field_name=item.target.id,
                            default_repr=def_repr[:48],
                            constraints_repr=cons[:64],
                            source_location=f"{mod.display_path}:{item.lineno}",
                        )
                    )
    return tuple(facts)


def _extract_unit_wakeups(
    scope_name: str,
    role_names: Sequence[str],
    modules: Sequence[_ParsedPythonModule],
) -> list[WakeupSubscriptionFact]:
    if not role_names:
        return []
    default_role = (
        "Coordinator"
        if "Coordinator" in role_names
        else next((r for r in role_names if r != "Checker"), role_names[0])
    )
    facts: list[WakeupSubscriptionFact] = []
    seen: set[tuple[str, str, str]] = set()
    for mod in modules:
        for fn in mod.functions:
            if not fn.wakeup_calls:
                continue
            hint_low = f"{fn.class_name or ''} {fn.func_name} {mod.path.stem}".lower()
            matched_role = next(
                (r for r in role_names if r.lower() in hint_low),
                default_role,
            )
            ctrl_id = f"{scope_name}::{matched_role}"
            for kind, lineno, kw_map in fn.wakeup_calls:
                loc = f"{mod.display_path}:{lineno}"
                fam: Any = "lifecycle_or_stop"
                detail = kind
                gate = ", ".join(f"{k}={v}" for k, v in kw_map.items()) or "event_driven"
                if "wait_for_session_activity" in kind:
                    fam = "lineage_retirement"
                    wait_fn = getattr(session_monitor, "wait_for_session_activity", session_monitor)
                    doc = inspect.getdoc(wait_fn) or kind
                    detail = doc.splitlines()[0][:110]
                elif "inflight" in kind or "pulse" in kind or "evaluate_wakeup_signals" in kind:
                    fam = "inflight_pulse"
                    doc = inspect.getdoc(inflight_pulse.InFlightPulseMonitor) or kind
                    detail = doc.splitlines()[0][:110]
                elif "watchdog" in kind:
                    fam = "peer_controller_event"
                    detail = "Watchdog / parent controller wakeup signal"
                elif "stall" in kind or "streak" in kind or "retire" in kind:
                    fam = "frontier_stall_streak"
                    fn_obj = getattr(lineage_queries, "compute_settled_since_primary_advance", None)
                    detail = (inspect.getdoc(fn_obj) or kind).splitlines()[0][:110]
                elif "sleep" in kind or "wait_for" in kind:
                    fam = "periodic_timer"
                sig = (ctrl_id, fam, detail)
                if sig not in seen:
                    seen.add(sig)
                    facts.append(WakeupSubscriptionFact(ctrl_id, fam, detail, gate[:80], loc))
    return facts


# ---------------------------------------------------------------------------
# 9. Fast Single-Pass Python Module AST Indexer (Cached by `(path, mtime_ns)`)
# ---------------------------------------------------------------------------


def _collect_workflow_python_modules(
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
) -> tuple[_ParsedPythonModule, ...]:
    """Collect and parse Python modules belonging to `workflow_obj` and its workflow MRO bases."""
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
        top_pkg = mod_name.split(".", 1)[0]
        if top_pkg in (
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
            src_posix = src_path.as_posix()
            if "/site-packages/" in src_posix or "/lib/python" in src_posix:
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
    """Parse and index a Python file once in a single linear AST pass (cached by `mtime_ns`)."""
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
    strings: dict[str, str] = {}
    class_tools: dict[str, str] = {}
    class_bases: dict[str, tuple[str, ...]] = {}
    class_attr_types: dict[str, dict[str, str]] = {}
    functions: list[_FunctionRecord] = []

    def _index_fn(
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        cls_name: str | None,
    ) -> None:
        qual = f"{cls_name}.{fn_node.name}" if cls_name else fn_node.name
        doc = (ast.get_docstring(fn_node) or "").strip().splitlines()
        doc_head = doc[0].strip()[:100] if doc else ""
        called_names: set[str] = set()
        called_methods: set[str] = set()
        edges: list[_CallEdge] = []
        offloaded: set[str] = set()
        self_types: dict[str, str] = {}
        resets: list[int] = []
        uncond_resets: list[int] = []
        rotations: list[int] = []
        wakeups: list[tuple[str, int, Mapping[str, str]]] = []

        def _walk_fn(cur: ast.AST, *, loop_depth: int, if_depth: int, in_exc: bool) -> None:
            for ch in ast.iter_child_nodes(cur):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(ch, ast.ExceptHandler):
                    _walk_fn(ch, loop_depth=loop_depth, if_depth=if_depth, in_exc=True)
                    continue
                if isinstance(ch, ast.If):
                    t_low = ast.unparse(ch.test).lower()
                    is_fault = any(
                        w in t_low
                        for w in ("rollback", "fault", "crash", "abort", "cancel", "cleanup")
                    )
                    _walk_fn(
                        ch.test, loop_depth=loop_depth, if_depth=if_depth, in_exc=in_exc or is_fault
                    )
                    for s in ch.body:
                        _walk_fn(
                            s,
                            loop_depth=loop_depth,
                            if_depth=if_depth + 1,
                            in_exc=in_exc or is_fault,
                        )
                    for s in ch.orelse:
                        _walk_fn(s, loop_depth=loop_depth, if_depth=if_depth + 1, in_exc=in_exc)
                    continue
                nxt_loop = loop_depth + int(
                    isinstance(ch, (ast.For, ast.AsyncFor, ast.While, ast.comprehension))
                )
                if (
                    fn_node.name == "__init__"
                    and isinstance(ch, (ast.Assign, ast.AnnAssign))
                    and isinstance(ch.value, ast.Call)
                ):
                    cname = _fast_dotted_name(ch.value.func)
                    if cname and cname.rsplit(".", 1)[-1][:1].isupper():
                        tgts = ch.targets if isinstance(ch, ast.Assign) else [ch.target]
                        for tgt in tgts:
                            if (
                                isinstance(tgt, ast.Attribute)
                                and isinstance(tgt.value, ast.Name)
                                and tgt.value.id == "self"
                            ):
                                self_types[tgt.attr] = cname.rsplit(".", 1)[-1]
                if isinstance(ch, ast.Call):
                    dotted = _fast_dotted_name(ch.func)
                    if isinstance(ch.func, ast.Name):
                        called_names.add(ch.func.id)
                    elif isinstance(ch.func, ast.Attribute):
                        called_methods.add(ch.func.attr)

                    if dotted in ("asyncio.to_thread", "to_thread") or dotted.endswith(
                        ".run_in_executor"
                    ):
                        idx_arg = (
                            1 if dotted.endswith(".run_in_executor") and len(ch.args) >= 2 else 0
                        )
                        if len(ch.args) > idx_arg:
                            t_str = _fast_dotted_name(ch.args[idx_arg]) or ast.unparse(
                                ch.args[idx_arg]
                            )
                            offloaded.add(t_str.rsplit(".", 1)[-1])
                        continue

                    if dotted.endswith(".reset_conversation") or dotted == "reset_conversation":
                        resets.append(ch.lineno)
                        if nxt_loop > 0 and if_depth == 0 and not in_exc:
                            uncond_resets.append(ch.lineno)
                    elif any(
                        tok in dotted.lower()
                        for tok in ("rotate_conversation", "watermark_rotat", "maybe_rotate")
                    ):
                        rotations.append(ch.lineno)

                    if any(
                        tok in dotted
                        for tok in (
                            "wait_for_session_activity",
                            "evaluate_wakeup_signals",
                            "consume_watchdog_wake_reasons",
                            "compute_settled_since_primary_advance",
                            "asyncio.sleep",
                            "asyncio.wait_for",
                        )
                    ):
                        kw_map = {
                            kw.arg: ast.unparse(kw.value)[:40] for kw in ch.keywords if kw.arg
                        }
                        wakeups.append((dotted, ch.lineno, kw_map))

                    if not in_exc:
                        is_micro_sleep = (
                            dotted == "time.sleep"
                            and ch.args
                            and isinstance(ch.args[0], ast.Constant)
                            and isinstance(ch.args[0].value, (int, float))
                            and ch.args[0].value <= 0.05
                        )
                        if dotted in _S1_BLOCKING_SINKS and not is_micro_sleep:
                            edges.append(_CallEdge("sink_s1", dotted, ch.lineno, nxt_loop > 0))
                        elif (
                            isinstance(ch.func, ast.Attribute)
                            and ch.func.attr in ("wait", "communicate")
                            and "popen" in (_fast_dotted_name(ch.func.value) or "").lower()
                        ):
                            edges.append(
                                _CallEdge(
                                    "sink_s1",
                                    dotted or f"Popen.{ch.func.attr}",
                                    ch.lineno,
                                    nxt_loop > 0,
                                )
                            )
                        elif dotted in _S2_TREE_WALK_SINKS or (
                            isinstance(ch.func, ast.Attribute) and ch.func.attr == "rglob"
                        ):
                            edges.append(
                                _CallEdge(
                                    "sink_s2", dotted or "Path.rglob", ch.lineno, nxt_loop > 0
                                )
                            )
                        elif isinstance(ch.func, ast.Name):
                            edges.append(_CallEdge("name", ch.func.id, ch.lineno, nxt_loop > 0))
                        elif isinstance(ch.func, ast.Attribute) and isinstance(
                            ch.func.value, ast.Name
                        ):
                            b_id = ch.func.value.id
                            if b_id in ("self", "cls") and cls_name:
                                edges.append(
                                    _CallEdge(
                                        "self", (cls_name, ch.func.attr), ch.lineno, nxt_loop > 0
                                    )
                                )
                            else:
                                edges.append(
                                    _CallEdge("attr", (b_id, ch.func.attr), ch.lineno, nxt_loop > 0)
                                )

                _walk_fn(ch, loop_depth=nxt_loop, if_depth=if_depth, in_exc=in_exc)

        _walk_fn(fn_node, loop_depth=0, if_depth=0, in_exc=False)
        functions.append(
            _FunctionRecord(
                qualname=qual,
                class_name=cls_name,
                func_name=fn_node.name,
                is_async=isinstance(fn_node, ast.AsyncFunctionDef),
                lineno=fn_node.lineno,
                end_lineno=fn_node.end_lineno or fn_node.lineno,
                docstring_head=doc_head,
                ast_node=fn_node,
                called_names=frozenset(called_names),
                called_methods=frozenset(called_methods),
                call_edges=tuple(edges),
                offloaded_targets=frozenset(offloaded),
                self_attr_types=self_types,
                reset_lines=tuple(resets),
                unconditional_loop_reset_lines=tuple(uncond_resets),
                rotation_lines=tuple(rotations),
                wakeup_calls=tuple(wakeups),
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
        elif isinstance(top, (ast.Assign, ast.AnnAssign)):
            if isinstance(top.value, ast.Constant) and isinstance(top.value.value, str):
                tgts = top.targets if isinstance(top, ast.Assign) else [top.target]
                for t in tgts:
                    if isinstance(t, ast.Name):
                        strings[t.id] = top.value.value
        elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _index_fn(top, None)
        elif isinstance(top, ast.ClassDef):
            class_bases[top.name] = tuple(_fast_dotted_name(b) or ast.unparse(b) for b in top.bases)
            c_attrs: dict[str, str] = {}
            for item in top.body:
                if isinstance(item, (ast.Assign, ast.AnnAssign)):
                    tgts = item.targets if isinstance(item, ast.Assign) else [item.target]
                    for t in tgts:
                        if isinstance(t, ast.Name):
                            if isinstance(item.value, ast.Constant) and isinstance(
                                item.value.value, str
                            ):
                                if t.id == "tool_name":
                                    class_tools[top.name] = item.value.value
                                else:
                                    strings[t.id] = item.value.value
                            if isinstance(item, ast.AnnAssign):
                                ann = _fast_dotted_name(item.annotation) or ast.unparse(
                                    item.annotation
                                )
                                c_attrs[t.id] = ann.split("[", 1)[0].strip()
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _index_fn(item, top.name)
            for fn_rec in functions:
                if fn_rec.class_name == top.name and fn_rec.func_name == "__init__":
                    c_attrs.update(fn_rec.self_attr_types)
            class_attr_types[top.name] = c_attrs

    parsed_mod = _ParsedPythonModule(
        path=resolved,
        display_path=format_display_path(resolved),
        module_name=mod_name,
        tree=tree,
        imports=imports,
        string_symbols=strings,
        class_tool_names=class_tools,
        class_bases=class_bases,
        class_attr_types=class_attr_types,
        functions=tuple(functions),
        fn_by_qual={f.qualname: f for f in functions},
    )
    _PARSED_MODULE_CACHE[cache_key] = parsed_mod
    return parsed_mod
