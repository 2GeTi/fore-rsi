# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Self-describing `<var_name>` Jinja2 AST variable probing and boolean branch discovery."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import meta
from jinja2 import nodes as jnodes

from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.telemetry_header import build_zero_prose_telemetry_header

from .schema_and_ast import collect_template_chain_asts

__all__ = [
    "ProbedAttrDict",
    "discover_boolean_mode_flags",
    "is_distinct_branch_variant",
    "render_ast_probed",
]

BACKTICK_CALL_NAME_RE = re.compile(r"`([a-z][a-z0-9_]{2,})\s*(?:\([^`]*\))?`")
AST_USAGE_CACHE: dict[tuple[int, str], AstVariableUsage] = {}
BOOLEAN_FLAGS_CACHE: dict[tuple[int, str], list[tuple[str, bool]]] = {}
STANDARD_RENDER_METHOD_OWNERS: frozenset[str] = frozenset(
    {
        "TaskPoolWorkflow",
        "TaskDefaultWorkflow",
        "SidecarCheckerWorkflow",
        "SidecarWatchdogWorkflow",
    }
)
STRING_VAR_SUFFIXES: tuple[str, ...] = (
    "_path",
    "_headline",
    "_id",
    "_name",
    "_header",
    "mode",
    "scope",
)
LIST_ATTR_SUFFIXES: tuple[str, ...] = (
    "_ids",
    "_files",
    "_paths",
    "_reasons",
    "_reports",
    "_nodes",
    "nodes_summary",
)


class ProbedAttrDict(dict[str, Any]):
    """Self-describing mapping for Jinja2 AST trial renders (`<owner.attr>` on unseen keys)."""

    def __init__(self, owner: str, initial: Mapping[str, Any] | None = None) -> None:
        super().__init__(initial or {})
        self.owner = owner

    def __missing__(self, key: str) -> str:
        placeholder = f"<{self.owner}.{key}>"
        self[key] = placeholder
        return placeholder

    def model_dump(self, **kwargs: Any) -> ProbedAttrDict:
        """Support Pydantic `.model_dump(mode='json')` calls inside Jinja2 templates."""
        del kwargs
        return ProbedAttrDict(self.owner, self)


@dataclass(frozen=True, slots=True)
class AstVariableUsage:
    """Inferred variable shapes extracted from a Jinja2 template inheritance AST chain."""

    undeclared: frozenset[str]
    loop_attrs: Mapping[str, set[str]]
    loop_tuples: Mapping[str, int]
    numeric_vars: frozenset[str]
    string_vars: frozenset[str]
    list_vars: frozenset[str]
    printed_vars: frozenset[str]
    filter_defaults: Mapping[str, Any]
    attr_map: Mapping[str, ProbedAttrDict]


def render_ast_probed(
    env: Any,
    template_rel: str,
    workflow_obj: BaseWorkflow,
    task_path: Path,
    role_schemas: Mapping[str, Any],
    preferred_tools: tuple[str, ...] = (),
    *,
    context_overrides: Mapping[str, Any] | None = None,
) -> str:
    """Synthesize self-describing `<var_name>` context from Jinja2 AST chains and render `template_rel`.

    Called by `cross_sections` to produce 100% untruncated `M0..M3` trial prompts.

    Probing flow:
        parse transitive `extends`/`include` ASTs --> infer scalar/list/object variable shapes
          --> bind workflow directories, MCP tool names, and `<var_name>` placeholders
          --> apply explicit branch `context_overrides` --> render full template string
    """
    usage_key = (id(env), template_rel)
    usage = AST_USAGE_CACHE.get(usage_key)
    if usage is None:
        chain = collect_template_chain_asts(env, template_rel)
        usage = scan_ast_variable_usage(chain)
        AST_USAGE_CACHE[usage_key] = usage

    sorted_tools = sorted(role_schemas)
    primary_preferred = next(
        (
            tool
            for tool in preferred_tools
            if tool.startswith(("complete_", "adopt_", "prepare_", "submit_"))
        ),
        None,
    )
    fallback_submit = next(
        (tool for tool in sorted_tools if tool.startswith("submit_")),
        "submit_action",
    )
    if primary_preferred is not None:
        submission_tool = primary_preferred
    elif preferred_tools:
        submission_tool = preferred_tools[0]
    else:
        submission_tool = fallback_submit

    default_spend: dict[str, Any] = {"combined_cost_usd": 0.0, "combined_tokens": 0}
    has_combined_spend = False
    for spend_owner in (workflow_obj, getattr(workflow_obj, "attached_parent", None)):
        spend_fn = getattr(spend_owner, "combined_spend_telemetry", None)
        if callable(spend_fn):
            with suppress(Exception):
                raw_spend = spend_fn()
                if isinstance(raw_spend, Mapping):
                    default_spend = dict(raw_spend)
                    has_combined_spend = True
                    break

    resolve_target_fn = getattr(workflow_obj, "resolve_target_session_dir", None)
    raw_target_dir = resolve_target_fn() if callable(resolve_target_fn) else None
    telemetry_target = (
        raw_target_dir.resolve()
        if isinstance(raw_target_dir, Path) and raw_target_dir.is_dir()
        else workflow_obj.session_directory.resolve()
    )

    defaults: dict[str, Any] = {
        "task_file": task_path,
        "startup_task_file": task_path,
        "revision": 1,
        "review_number": 1,
        "repository_root": str(workflow_obj.session_directory),
        "session_directory": workflow_obj.session_directory,
        "target_session_directory": telemetry_target,
        "shared_directory": workflow_obj.shared_directory,
        "workspaces_directory": getattr(
            workflow_obj,
            "workspaces_directory",
            workflow_obj.session_directory / "workspaces",
        ),
        "output_directory": workflow_obj.session_directory.parent,
        "operator_intent_path": telemetry_target / "shared" / "operator_intent.md",
        "allow_remote_pr_actions": False,
        "auto_resume_on_quota_reset": False,
        "network_reachability": "open",
        "change_ledger_headline": "Objective change ledger: <computed diff vs #0/parent>",
        "stop_conditions": ["<declared_stop_condition>"],
        "budget_status": default_spend,
        "spend_telemetry": default_spend,
        "combined_spend_telemetry": default_spend if has_combined_spend else None,
        "tool": submission_tool,
        "step_tool": submission_tool,
        "exploration_id": "0",
    }
    if "telemetry_header" in usage.undeclared:
        defaults["telemetry_header"] = build_zero_prose_telemetry_header(
            telemetry_target,
            wake_reasons=("scheduled_adaptive_checkin",),
        )
    if "inner_telemetry_header" in usage.undeclared:
        inner_target: Path | None = None
        for hook_name in ("resolve_active_inner_directory", "resolve_managed_inner_session_dir"):
            resolve_inner_fn = getattr(workflow_obj, hook_name, None)
            if callable(resolve_inner_fn):
                candidate_inner = resolve_inner_fn()
                if isinstance(candidate_inner, Path) and candidate_inner.is_dir():
                    inner_target = candidate_inner.resolve()
                    break
        if "telemetry_header" in usage.undeclared:
            if inner_target is not None and inner_target != telemetry_target:
                defaults["inner_telemetry_header"] = build_zero_prose_telemetry_header(
                    inner_target,
                    wake_reasons=("inner_progress_advanced",),
                )
                defaults["inner_session_directory"] = inner_target
            else:
                defaults["inner_telemetry_header"] = ""
                defaults["inner_session_directory"] = None
        else:
            effective_inner = inner_target if inner_target is not None else telemetry_target
            defaults["inner_telemetry_header"] = build_zero_prose_telemetry_header(
                effective_inner,
                wake_reasons=("inner_progress_advanced",),
            )

    context: dict[str, Any] = {}
    for var_name in usage.undeclared:
        if (
            not preferred_tools
            and var_name in {"tool", "step_tool"}
            and var_name in usage.filter_defaults
            and isinstance(usage.filter_defaults[var_name], str)
        ):
            context[var_name] = usage.filter_defaults[var_name]
        elif var_name in defaults:
            context[var_name] = defaults[var_name]
        elif var_name in {"knowledge_base", "shared_cache", "reference_sessions"} and hasattr(
            workflow_obj, var_name
        ):
            context[var_name] = getattr(workflow_obj, var_name)
        elif var_name in usage.filter_defaults and isinstance(
            usage.filter_defaults[var_name], (str, int, float, bool)
        ):
            context[var_name] = usage.filter_defaults[var_name]
        elif var_name.endswith("_tool"):
            prefix = var_name.removesuffix("_tool")
            matched_tool = next(
                (tool for tool in sorted_tools if tool.startswith(f"{prefix}_")),
                next((tool for tool in sorted_tools if prefix in tool), submission_tool),
            )
            context[var_name] = matched_tool
        elif var_name in usage.loop_tuples:
            tuple_width = usage.loop_tuples[var_name]
            context[var_name] = [tuple(f"<{var_name}_{idx}>" for idx in range(1, tuple_width + 1))]
        elif var_name in usage.loop_attrs:
            context[var_name] = build_loop_entry_placeholder(var_name, usage.loop_attrs[var_name])
        elif var_name in usage.attr_map:
            context[var_name] = usage.attr_map[var_name]
        elif var_name in usage.numeric_vars or var_name.endswith(("_number", "_count", "_index")):
            context[var_name] = 1
        elif var_name in usage.list_vars or var_name.endswith(LIST_ATTR_SUFFIXES):
            context[var_name] = [f"<{var_name}_item>"]
        elif (
            var_name in usage.string_vars
            or var_name in usage.printed_vars
            or var_name.endswith(STRING_VAR_SUFFIXES)
        ):
            context[var_name] = f"<{var_name}>"
        else:
            context[var_name] = []

    if context_overrides:
        context.update(context_overrides)

    render_fn = getattr(workflow_obj, "render_role_prompt", None)
    render_owner = (
        getattr(render_fn.__func__, "__qualname__", "").split(".", 1)[0]
        if callable(render_fn) and hasattr(render_fn, "__func__")
        else ""
    )
    if callable(render_fn) and render_owner not in STANDARD_RENDER_METHOD_OWNERS:
        return str(render_fn(template_rel, context))

    merged: dict[str, Any] = {
        "session_directory": workflow_obj.session_directory,
        "workspaces_directory": getattr(
            workflow_obj,
            "workspaces_directory",
            workflow_obj.session_directory / "workspaces",
        ),
        "shared_directory": workflow_obj.shared_directory,
        "shared_docs": workflow_obj.shared_docs,
        "shared_cache": workflow_obj.shared_cache,
        "reference_sessions": workflow_obj.reference_sessions,
    }
    for optional_attr in ("knowledge_base", "overview_report_path", "frontier_brief_path"):
        if hasattr(workflow_obj, optional_attr):
            merged[optional_attr] = getattr(workflow_obj, optional_attr)
    active_ctx_fn = getattr(workflow_obj, "active_prompt_context", None)
    extra_ctx_fn = getattr(workflow_obj, "extra_prompt_context", None)
    if callable(active_ctx_fn):
        raw_extra = active_ctx_fn()
        if isinstance(raw_extra, Mapping):
            merged.update(raw_extra)
    elif callable(extra_ctx_fn):
        raw_extra = extra_ctx_fn()
        if isinstance(raw_extra, Mapping):
            merged.update(raw_extra)
    if template_rel.startswith("coordinator/"):
        snap_fn = getattr(workflow_obj, "global_situation_snapshot", None)
        if callable(snap_fn):
            merged.setdefault("global_situation_snapshot", snap_fn())
    merged.update(context)
    return str(env.get_template(template_rel).render(merged))


def scan_ast_variable_usage(chain: Sequence[jnodes.Template]) -> AstVariableUsage:
    """Inspect a Jinja2 AST chain to infer scalar, iterable, and nested attribute shapes."""
    undeclared: set[str] = set().union(*(meta.find_undeclared_variables(tree) for tree in chain))
    loop_attrs: dict[str, set[str]] = {}
    loop_tuples: dict[str, int] = {}
    numeric_vars: set[str] = set()
    string_vars: set[str] = set()
    list_vars: set[str] = set()
    sliced_attr_chains: set[tuple[str, ...]] = set()
    printed_vars: set[str] = set()
    filter_defaults: dict[str, Any] = {}
    method_calls: set[tuple[str, str, bool]] = set()
    attr_map: dict[str, ProbedAttrDict] = {}

    def ensure_attr_owner(owner: str) -> ProbedAttrDict:
        existing = attr_map.get(owner)
        if existing is None:
            existing = ProbedAttrDict(owner)
            attr_map[owner] = existing
        return existing

    for tree in chain:
        for out_node in tree.find_all(jnodes.Output):
            for child in out_node.nodes:
                if isinstance(child, jnodes.Name):
                    printed_vars.add(child.name)

        for call_node in tree.find_all(jnodes.Call):
            if isinstance(call_node.node, jnodes.Getattr) and isinstance(
                call_node.node.node, jnodes.Name
            ):
                is_iterated = any(
                    isinstance(for_node.iter, jnodes.Call) and for_node.iter is call_node
                    for for_node in tree.find_all(jnodes.For)
                )
                method_calls.add((call_node.node.node.name, call_node.node.attr, is_iterated))

        for for_node in tree.find_all(jnodes.For):
            record_for_loop_shape(tree, for_node, ensure_attr_owner, loop_tuples, loop_attrs)

        for getitem_node in tree.find_all(jnodes.Getitem):
            if isinstance(getitem_node.arg, jnodes.Slice):
                if isinstance(getitem_node.node, jnodes.Name):
                    list_vars.add(getitem_node.node.name)
                elif isinstance(getitem_node.node, jnodes.Getattr):
                    chain_parts = extract_getattr_parts(getitem_node.node)
                    if chain_parts:
                        sliced_attr_chains.add(chain_parts)

        for node in tree.find_all((jnodes.Getattr, jnodes.Filter, jnodes.Mod, jnodes.Compare)):
            if isinstance(node, jnodes.Getattr):
                record_getattr_chain(node, ensure_attr_owner, sliced_attr_chains)
            elif isinstance(node, jnodes.Filter):
                if node.name == "list":
                    target_expr = (
                        node.node.node
                        if isinstance(node.node, jnodes.Filter) and node.node.name == "default"
                        else node.node
                    )
                    if isinstance(target_expr, jnodes.Name):
                        list_vars.add(target_expr.name)
                    elif isinstance(target_expr, jnodes.Getattr):
                        chain_parts = extract_getattr_parts(target_expr)
                        if chain_parts:
                            sliced_attr_chains.add(chain_parts)
                if isinstance(node.node, jnodes.Name):
                    var_name = node.node.name
                    if (
                        node.name == "default"
                        and node.args
                        and isinstance(node.args[0], jnodes.Const)
                    ):
                        filter_defaults.setdefault(var_name, node.args[0].value)
                        if isinstance(node.args[0].value, (int, float)) and not isinstance(
                            node.args[0].value, bool
                        ):
                            numeric_vars.add(var_name)
                    elif node.name in {"round", "int", "float", "abs"}:
                        numeric_vars.add(var_name)
                    elif node.name in {"join", "list"}:
                        list_vars.add(var_name)
                        loop_attrs.setdefault(var_name, set())
            elif (
                isinstance(node, jnodes.Compare)
                and isinstance(node.expr, jnodes.Name)
                and any(
                    isinstance(op.expr, jnodes.Const) and isinstance(op.expr.value, (int, float))
                    for op in node.ops
                )
            ):
                numeric_vars.add(node.expr.name)
            elif isinstance(node, jnodes.Mod) and isinstance(node.right, jnodes.Name):
                string_vars.add(node.right.name)

    for owner, method_name, is_iterable in method_calls:
        owner_dict = ensure_attr_owner(owner)
        owner_dict[method_name] = make_probed_method(owner, method_name, is_iterable, owner_dict)

    return AstVariableUsage(
        undeclared=frozenset(undeclared),
        loop_attrs=loop_attrs,
        loop_tuples=loop_tuples,
        numeric_vars=frozenset(numeric_vars),
        string_vars=frozenset(string_vars),
        list_vars=frozenset(list_vars),
        printed_vars=frozenset(printed_vars),
        filter_defaults=filter_defaults,
        attr_map=attr_map,
    )


def record_for_loop_shape(
    tree: jnodes.Template,
    for_node: jnodes.For,
    ensure_attr_owner: Callable[[str], ProbedAttrDict],
    loop_tuples: dict[str, int],
    loop_attrs: dict[str, set[str]],
) -> None:
    """Populate `loop_tuples`, `loop_attrs`, or attribute list rows for one `{% for %}` node."""
    if isinstance(for_node.iter, jnodes.Getattr) and isinstance(for_node.iter.node, jnodes.Name):
        owner_name = for_node.iter.node.name
        iter_attr = for_node.iter.attr
        target_name = for_node.target.name if isinstance(for_node.target, jnodes.Name) else None
        sub_attrs = {
            sub.attr
            for sub in tree.find_all(jnodes.Getattr)
            if target_name and isinstance(sub.node, jnodes.Name) and sub.node.name == target_name
        }
        if sub_attrs:
            row_sample: dict[str, Any] = {}
            for attr in sub_attrs:
                if attr == "metric":
                    row_sample[attr] = "score"
                elif attr == "direction":
                    row_sample[attr] = "higher"
                elif attr in {"value", "expected_value"}:
                    row_sample[attr] = 1
                else:
                    row_sample[attr] = f"<{attr}>"
            ensure_attr_owner(owner_name)[iter_attr] = [row_sample]
        else:
            ensure_attr_owner(owner_name)[iter_attr] = [f"<{owner_name}.{iter_attr}>"]
    elif isinstance(for_node.iter, jnodes.Name):
        if isinstance(for_node.target, jnodes.Tuple):
            loop_tuples[for_node.iter.name] = len(for_node.target.items)
        elif isinstance(for_node.target, jnodes.Name):
            target_name = for_node.target.name
            direct_attrs = {
                sub.attr
                for sub in tree.find_all(jnodes.Getattr)
                if isinstance(sub.node, jnodes.Name) and sub.node.name == target_name
            }
            nested_attrs = {
                f"{sub.node.attr}.{sub.attr}"
                for sub in tree.find_all(jnodes.Getattr)
                if isinstance(sub.node, jnodes.Getattr)
                and isinstance(sub.node.node, jnodes.Name)
                and sub.node.node.name == target_name
            }
            loop_attrs[for_node.iter.name] = direct_attrs | nested_attrs


def extract_getattr_parts(node: jnodes.Getattr) -> tuple[str, ...]:
    """Extract `('owner', 'child', ...)` from a dotted `jnodes.Getattr` chain, or `()` if dynamic."""
    parts: list[str] = []
    cursor_node: Any = node
    while isinstance(cursor_node, jnodes.Getattr):
        parts.append(cursor_node.attr)
        cursor_node = cursor_node.node
    if not isinstance(cursor_node, jnodes.Name):
        return ()
    return (cursor_node.name, *reversed(parts))


def record_getattr_chain(
    node: jnodes.Getattr,
    ensure_attr_owner: Callable[[str], ProbedAttrDict],
    sliced_attr_chains: set[tuple[str, ...]],
) -> None:
    """Populate nested `ProbedAttrDict` entries for dotted `a.b.c` attribute accesses."""
    full_chain = extract_getattr_parts(node)
    if not full_chain:
        return
    cursor_map: dict[str, Any] = ensure_attr_owner(full_chain[0])
    for depth, part in enumerate(full_chain[1:-1], start=1):
        nested_owner = ".".join(full_chain[: depth + 1])
        if not isinstance(cursor_map.get(part), dict):
            cursor_map[part] = ProbedAttrDict(nested_owner)
        cursor_map = cursor_map[part]
    leaf = full_chain[-1]
    if leaf in {"cost", "budget", "line", "revision", "number"}:
        leaf_default: Any = 1
    elif full_chain in sliced_attr_chains or leaf.endswith(LIST_ATTR_SUFFIXES):
        leaf_default = [f"<{'_'.join(full_chain)}_item>"]
    else:
        leaf_default = f"<{'_'.join(full_chain)}>"
    if full_chain in sliced_attr_chains and isinstance(cursor_map.get(leaf), str):
        cursor_map[leaf] = leaf_default
    else:
        cursor_map.setdefault(leaf, leaf_default)


def make_probed_method(
    owner_label: str,
    method_label: str,
    is_iterable: bool,
    owner_dict: Mapping[str, Any],
) -> Callable[..., Any]:
    """Build a side-effect-free stub method for `.method()` calls discovered in Jinja2 ASTs."""

    def probed_method(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        if is_iterable:
            return [f"<{owner_label}.{method_label}>"]
        snapshot = {key: val for key, val in owner_dict.items() if not callable(val)}
        return defaultdict(lambda: ["score"], snapshot)

    return probed_method


def build_loop_entry_placeholder(var_name: str, attr_paths: set[str]) -> list[Any]:
    """Synthesize a single-element list of self-describing `<attr>` items for `{% for %}`."""
    entry_obj: dict[str, Any] = ProbedAttrDict(f"{var_name}_item")
    ordered_paths = sorted(attr_paths, key=lambda item: ("." not in item, item))
    for attr_path in ordered_paths:
        if "." in attr_path:
            top_key, sub_key = attr_path.split(".", 1)
            if not isinstance(entry_obj.get(top_key), dict):
                entry_obj[top_key] = ProbedAttrDict(top_key)
            entry_obj[top_key][sub_key] = f"<{top_key}.{sub_key}>"
        else:
            entry_val: Any = ["module.py"] if attr_path == "target_modules" else f"<{attr_path}>"
            entry_obj.setdefault(attr_path, entry_val)
    return [entry_obj] if entry_obj else [f"<{var_name}_item>"]


def discover_boolean_mode_flags(
    env: Any,
    template_rel: str,
) -> list[tuple[str, bool]]:
    """Return `(var_name, default_bool)` mode flags declared via `| default(true/false)` in ASTs."""
    cache_key = (id(env), template_rel)
    cached_flags = BOOLEAN_FLAGS_CACHE.get(cache_key)
    if cached_flags is not None:
        return list(cached_flags)
    flags: dict[str, bool] = {}
    for tree in collect_template_chain_asts(env, template_rel):
        for node in tree.find_all(jnodes.Filter):
            if (
                node.name == "default"
                and isinstance(node.node, jnodes.Name)
                and node.args
                and isinstance(node.args[0], jnodes.Const)
                and isinstance(node.args[0].value, bool)
            ):
                var_name = node.node.name
                if var_name != "allow_remote_pr_actions":
                    flags.setdefault(var_name, node.args[0].value)
    result = sorted(flags.items())
    BOOLEAN_FLAGS_CACHE[cache_key] = result
    return list(result)


def is_distinct_branch_variant(
    candidate_body: str,
    existing_bodies: Sequence[str],
) -> bool:
    """Return `True` when flipping a boolean mode flag exposes new tool tokens or `>= 4` new lines."""
    normalized_candidate = candidate_body.strip()
    if not normalized_candidate:
        return False
    candidate_lines = {line.strip() for line in normalized_candidate.splitlines() if line.strip()}
    candidate_tools = set(BACKTICK_CALL_NAME_RE.findall(normalized_candidate))
    covered_lines: set[str] = set()
    covered_tools: set[str] = set()
    for body in existing_bodies:
        if body.strip() == normalized_candidate:
            return False
        covered_lines.update(line.strip() for line in body.splitlines() if line.strip())
        covered_tools.update(BACKTICK_CALL_NAME_RE.findall(body))
    if candidate_tools - covered_tools:
        return True
    return len(candidate_lines - covered_lines) >= 4
