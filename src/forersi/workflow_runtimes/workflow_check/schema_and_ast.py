# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Live FastMCP JSON Schema linting, Jinja2 AST chain auditing, and MCP tool-drift verification."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from jinja2 import TemplateError
from jinja2 import nodes as jnodes

from forersi.agent_runtimes.tool_mcp import create_tool_mcp
from forersi.utils.prompt_renderer import build_prompt_environment
from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "audit_rendered_prompt_tool_drift",
    "collect_schema_vocabulary",
    "collect_template_chain_asts",
    "extract_and_lint_mcp_schemas",
    "get_cached_prompt_environment",
    "verify_workflow_templates_ast",
]

PROMPT_ENV_CACHE: dict[tuple[Path, ...], Any] = {}
TEMPLATE_CHAIN_AST_CACHE: dict[tuple[int, str], tuple[jnodes.Template, ...]] = {}
SCHEMA_VOCAB_CACHE: dict[tuple[int, int], tuple[frozenset[str], frozenset[str]]] = {}


def get_cached_prompt_environment(prompts_dirs: Sequence[Path]) -> Any:
    """Return a cached Jinja2 `Environment` keyed by resolved `prompts_dirs`."""
    key = tuple(Path(p).resolve() for p in prompts_dirs if Path(p).is_dir())
    cached = PROMPT_ENV_CACHE.get(key)
    if cached is None:
        cached = build_prompt_environment(key)
        PROMPT_ENV_CACHE[key] = cached
    return cached


TOOL_VERB_PATTERN = (
    r"(?:submit|complete|request|announce|switch|claim|set_experiment|"
    r"track_experiment|return_queued|list_experiments|list_team|send_team|"
    r"create_|promote_|retire_|replace_|steer_|authorize_|resume_workflow|"
    r"stop_workflow|relay_|confirm_|report_no_viable)[a-z0-9_]*"
)
BARE_TOOL_TOKEN_RE = re.compile(rf"`({TOOL_VERB_PATTERN})`")
TOOL_PREFIX_RE = re.compile(rf"^{TOOL_VERB_PATTERN}$")
CALL_TOKEN_RE = re.compile(r"`([a-z][a-z0-9_]{2,})\s*\(([^`]*)\)`")
KWARG_NAME_RE = re.compile(r"\b([a-z][a-z0-9_]*)\s*=(?!=)")
NESTED_MUSTACHE_RE = re.compile(r"\{\{[^}]*\{\{|\{%[^%]*\{\{")
HTML_COMMENT_JINJA_RE = re.compile(r"<!--[\s\S]*?(?:\{\{|\{%)[\s\S]*?-->")

NATIVE_CLI_TOOLS: frozenset[str] = frozenset({"request_user_input"})
NON_TOOL_PYTHON_CALLS: frozenset[str] = frozenset(
    {
        "dict",
        "enumerate",
        "field",
        "filter",
        "format",
        "getattr",
        "int",
        "list",
        "max",
        "min",
        "model_copy",
        "model_dump",
        "model_validate",
        "open",
        "print",
        "range",
        "read_text",
        "replace",
        "round",
        "run_subworkflow",
        "set",
        "setattr",
        "sorted",
        "str",
        "sum",
        "tuple",
        "write_text",
    }
)


def extract_and_lint_mcp_schemas(
    workflow_name: str,
    role_name: str,
    agent_instance: BaseAgent,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Extract live FastMCP JSON schemas and verify descriptions, required keys, and JSON safety."""
    mcp_server = create_tool_mcp(agent_instance.agent_runtime.tools)
    schemas: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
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

        raw_props = tool.parameters.get("properties")
        if isinstance(raw_props, Mapping):
            properties = raw_props
        else:
            properties = {}
            issues.append(f"[{workflow_name}::{role_name}] Tool `{tool.name}` lacks `properties`.")

        required_keys = tool.parameters.get("required", [])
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
                f"{sorted(missing_required)} missing."
            )

        first_line = description.splitlines()[0] if description else ""
        schemas[tool.name] = {
            "description": first_line,
            "parameters": tool.parameters,
            "required": list(required_keys),
            "properties": sorted(properties.keys()),
        }
    return schemas, issues


def collect_schema_vocabulary(
    role_schemas: Mapping[str, Mapping[str, Any]],
    all_role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> tuple[set[str], set[str]]:
    """Collect parameter names and JSON Schema `enum`/`const` strings across MCP tool schemas."""
    vocab_key = (id(role_schemas), id(all_role_schemas) if all_role_schemas is not None else 0)
    if (cached_vocab := SCHEMA_VOCAB_CACHE.get(vocab_key)) is not None:
        return set(cached_vocab[0]), set(cached_vocab[1])
    param_names: set[str] = set()
    enum_values: set[str] = set()

    def walk_schema(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        for enum_item in node.get("enum", ()):
            if isinstance(enum_item, str):
                enum_values.add(enum_item)
        const_val = node.get("const")
        if isinstance(const_val, str):
            enum_values.add(const_val)

        raw_props = node.get("properties")
        if isinstance(raw_props, Mapping):
            for prop_key, sub_node in raw_props.items():
                param_names.add(str(prop_key))
                walk_schema(sub_node)

        for container_key in ("items", "additionalProperties", "$defs"):
            container = node.get(container_key)
            if isinstance(container, Mapping):
                sub_nodes = container.values() if container_key == "$defs" else (container,)
                for sub_node in sub_nodes:
                    walk_schema(sub_node)

        for union_key in ("anyOf", "oneOf", "allOf"):
            variants = node.get(union_key)
            if isinstance(variants, Sequence) and not isinstance(variants, (str, bytes)):
                for sub_node in variants:
                    walk_schema(sub_node)

    peer_schema_maps = (role_schemas, *(all_role_schemas or {}).values())
    for schema_map in peer_schema_maps:
        for tool_meta in schema_map.values():
            if schema_map is role_schemas:
                param_names.update(tool_meta.get("properties", ()))
            walk_schema(tool_meta.get("parameters"))
    SCHEMA_VOCAB_CACHE[vocab_key] = (frozenset(param_names), frozenset(enum_values))
    return param_names, enum_values


def collect_template_chain_asts(
    env: Any,
    template_name: str,
    visited: set[str] | None = None,
) -> list[jnodes.Template]:
    """Parse `template_name` plus transitive `{% extends %}` and `{% include %}` AST trees."""
    top_level = visited is None
    cache_key = (id(env), template_name)
    if top_level and (cached_chain := TEMPLATE_CHAIN_AST_CACHE.get(cache_key)) is not None:
        return list(cached_chain)
    seen = set() if visited is None else visited
    if template_name in seen or env.loader is None:
        return []
    seen.add(template_name)
    source_text = env.loader.get_source(env, template_name)[0]
    tree = env.parse(source_text, name=template_name)
    asts = [tree]
    for node in tree.find_all((jnodes.Extends, jnodes.Include)):
        if isinstance(node.template, jnodes.Const) and isinstance(node.template.value, str):
            with suppress(TemplateError):
                asts.extend(collect_template_chain_asts(env, node.template.value, seen))
    if top_level:
        TEMPLATE_CHAIN_AST_CACHE[cache_key] = tuple(asts)
    return asts


def verify_workflow_templates_ast(
    workflow_name: str,
    prompts_dirs: Sequence[Path],
    role_tool_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    include_prefixes: frozenset[str] | None = None,
    extra_search_dirs: Sequence[Path] = (),
) -> tuple[int, int, list[str], list[str]]:
    """Parse `.j2` templates across every branch and check inheritance blocks and tool drift."""
    violations: list[str] = []
    advisories: list[str] = []
    seen_templates: set[str] = set()
    branch_count = 0

    resolved_dirs = tuple(Path(p).resolve() for p in prompts_dirs if Path(p).is_dir())
    if not resolved_dirs:
        return 0, 0, violations, advisories

    search_dirs = tuple(
        dict.fromkeys(
            (
                *(Path(p).resolve() for p in extra_search_dirs if Path(p).is_dir()),
                *resolved_dirs,
            )
        )
    )
    env = get_cached_prompt_environment(search_dirs)
    for root in resolved_dirs:
        for j2_path in sorted(root.rglob("*.j2")):
            rel_name = j2_path.relative_to(root).as_posix()
            role_prefix = rel_name.split("/", 1)[0] if "/" in rel_name else ""
            if include_prefixes is not None and role_prefix not in include_prefixes:
                continue
            if rel_name in seen_templates:
                continue
            seen_templates.add(rel_name)
            raw_text = j2_path.read_text(encoding="utf-8")

            if NESTED_MUSTACHE_RE.search(raw_text):
                violations.append(
                    f"[{workflow_name}::{rel_name}] Nested Jinja delimiter inside directive."
                )
            if HTML_COMMENT_JINJA_RE.search(raw_text):
                violations.append(
                    f"[{workflow_name}::{rel_name}] HTML comment wraps active Jinja directive."
                )
            try:
                tree = env.parse(raw_text, name=rel_name, filename=str(j2_path))
            except TemplateError as err:
                violations.append(f"[{workflow_name}::{rel_name}] Jinja2 AST syntax error: {err}")
                continue

            for if_node in tree.find_all(jnodes.If):
                branch_count += 1 + len(if_node.elif_) + int(bool(if_node.else_))
            for filter_node in tree.find_all(jnodes.Filter):
                if filter_node.name not in env.filters:
                    violations.append(
                        f"[{workflow_name}::{rel_name}] Unregistered filter `| {filter_node.name}`."
                    )
            for test_node in tree.find_all(jnodes.Test):
                if test_node.name not in env.tests:
                    violations.append(
                        f"[{workflow_name}::{rel_name}] Unregistered test `is {test_node.name}`."
                    )

            if env.loader is not None:
                violations.extend(verify_template_links(workflow_name, rel_name, env, tree))

            role_schemas = role_tool_map.get(role_prefix)
            if role_schemas is not None:
                static_literal_text = "\n".join(
                    data_node.data for data_node in tree.find_all(jnodes.TemplateData)
                )
                drift_violations, drift_advisories = audit_rendered_prompt_tool_drift(
                    f"{workflow_name}::AST({rel_name})",
                    static_literal_text,
                    role_schemas,
                    workflow_all_role_schemas=role_tool_map,
                )
                violations.extend(drift_violations)
                advisories.extend(drift_advisories)

    return (
        len(seen_templates),
        branch_count,
        list(dict.fromkeys(violations)),
        list(dict.fromkeys(advisories)),
    )


def verify_template_links(
    workflow_name: str,
    rel_name: str,
    env: Any,
    tree: jnodes.Template,
) -> list[str]:
    """Verify `{% extends %}` block overrides and non-optional `{% include %}` targets."""
    issues: list[str] = []
    for ext_node in tree.find_all(jnodes.Extends):
        if not (
            isinstance(ext_node.template, jnodes.Const) and isinstance(ext_node.template.value, str)
        ):
            continue
        parent_tpl = ext_node.template.value
        try:
            parent_asts = collect_template_chain_asts(env, parent_tpl)
            parent_blocks = {
                blk.name for parent_ast in parent_asts for blk in parent_ast.find_all(jnodes.Block)
            }
            child_blocks = {blk.name for blk in tree.find_all(jnodes.Block)}
            dead_blocks = child_blocks - parent_blocks
            if dead_blocks:
                issues.append(
                    f"[{workflow_name}::{rel_name}] Dead block override(s) "
                    f"{sorted(dead_blocks)} missing in `{parent_tpl}`."
                )
        except TemplateError as err:
            issues.append(f"[{workflow_name}::{rel_name}] Broken `extends '{parent_tpl}'`: {err}")

    for inc_node in tree.find_all(jnodes.Include):
        if not (
            isinstance(inc_node.template, jnodes.Const)
            and isinstance(inc_node.template.value, str)
            and not inc_node.ignore_missing
        ):
            continue
        inc_target = inc_node.template.value
        with suppress(TemplateError):
            env.loader.get_source(env, inc_target)
            continue
        issues.append(f"[{workflow_name}::{rel_name}] Broken `include '{inc_target}'`.")
    return issues


def audit_rendered_prompt_tool_drift(
    label: str,
    rendered_text: str,
    role_schemas: Mapping[str, Mapping[str, Any]],
    *,
    workflow_all_role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> tuple[list[str], list[str]]:
    """Cross-check MCP tool names and keyword arguments in `rendered_text` against `role_schemas`."""
    violations: list[str] = []
    advisories: list[str] = []
    known_tools = set(role_schemas)
    params, enums = collect_schema_vocabulary(role_schemas, workflow_all_role_schemas)
    known_tokens = known_tools | params | enums | NATIVE_CLI_TOOLS
    peer_tools = {
        peer_tool
        for peer_map in (workflow_all_role_schemas or {}).values()
        for peer_tool in peer_map
    }

    for match in BARE_TOOL_TOKEN_RE.finditer(rendered_text):
        token = match.group(1)
        if token not in known_tokens:
            violations.append(
                f"[{label}] Instructs calling `{token}`, absent from {sorted(known_tools)}."
            )

    for match in CALL_TOKEN_RE.finditer(rendered_text):
        tool_name = match.group(1)
        arg_text = match.group(2)
        if tool_name not in known_tools:
            has_kwargs = bool(KWARG_NAME_RE.search(arg_text))
            looks_like_tool_call = TOOL_PREFIX_RE.match(tool_name) is not None or (
                has_kwargs
                and tool_name not in NON_TOOL_PYTHON_CALLS
                and tool_name not in peer_tools
            )
            if looks_like_tool_call and tool_name not in known_tokens:
                violations.append(
                    f"[{label}] Call `{tool_name}(...)` references unregistered tool "
                    f"({sorted(known_tools)})."
                )
            continue

        allowed_kwargs = set(role_schemas[tool_name].get("properties", ()))
        used_kwargs = set(KWARG_NAME_RE.findall(arg_text))
        unknown_kwargs = used_kwargs - allowed_kwargs
        if unknown_kwargs:
            violations.append(
                f"[{label}] Call `{tool_name}(...)` passes undeclared param(s) "
                f"{sorted(unknown_kwargs)}."
            )
        if "..." not in arg_text and arg_text.count("=") >= 5:
            omitted_kwargs = allowed_kwargs - used_kwargs
            if omitted_kwargs:
                advisories.append(
                    f"[{label}] Signature `{tool_name}(...)` omits optional param(s) "
                    f"{sorted(omitted_kwargs)}."
                )

    return list(dict.fromkeys(violations)), list(dict.fromkeys(advisories))
