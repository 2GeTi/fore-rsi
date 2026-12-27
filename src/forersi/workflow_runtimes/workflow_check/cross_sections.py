# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""100% unfolded call-site prompt cross-sections, Turn 1..4 byte growth, and `--reference` snapshots."""

from __future__ import annotations

import ast
import json
import shutil
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, meta
from jinja2 import nodes as jnodes

from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.telemetry_header import build_zero_prose_telemetry_header

from .models import (
    ContextDocument,
    ContinuousWindowByteProfile,
    ConversationContinuityKind,
    PromptCallSiteBinding,
    PromptCrossSection,
    ReferenceRealitySnapshot,
    RoleLifecycleSummary,
    StateGraphSummary,
)
from .static_contracts import (
    audit_rendered_prompt_tool_drift,
    collect_template_chain_asts,
    get_cached_prompt_environment,
)

__all__ = [
    "CompanionSidecarSpec",
    "build_prompt_growth_markdown",
    "clear_cross_section_caches",
    "collect_check_context_documents",
    "profile_continuous_window_growth",
    "render_call_site_cross_sections",
    "snapshot_reference_reality_in_sandbox",
]

_STICKY_STATIC_VIOLATION_BYTES = 4_096
_MAX_SINGLE_DOCUMENT_BYTES = 64 * 1024
_EXCLUDED_SHARED_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", "node_modules"}
)
_PLATFORM_RUNTIME_TOOLS: frozenset[str] = frozenset(
    [
        "delegate_subagent",
        "send_team_message",
        "rotate_coordinator_session",
    ]
)
_STANDARD_RENDER_METHOD_OWNERS: frozenset[str] = frozenset(
    ["TaskPoolWorkflow", "TaskDefaultWorkflow", "SidecarCheckerWorkflow", "SidecarWatchdogWorkflow"]
)
_STRING_VAR_SUFFIXES: tuple[str, ...] = (
    "_path",
    "_headline",
    "_id",
    "_name",
    "_header",
    "mode",
    "scope",
)
_LIST_ATTR_SUFFIXES: tuple[str, ...] = (
    "_ids",
    "_files",
    "_paths",
    "_reasons",
    "_reports",
    "_nodes",
    "nodes_summary",
)
_BINARY_SUFFIXES: frozenset[str] = frozenset(
    [
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".zst",
        ".whl",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".bin",
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".onnx",
        ".npy",
        ".npz",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".wal",
        ".shm",
    ]
)


@dataclass(frozen=True, slots=True)
class CompanionSidecarSpec:
    """Mounted companion sidecar workflow paired with its role agent and prompt search roots."""

    role_name: str
    sidecar_name: str
    sidecar_obj: BaseWorkflow
    agent_instance: BaseAgent
    prompts_dirs: tuple[Path, ...]
    prompt_prefixes: tuple[str, ...]
    templates_checked: int = 0
    branches_checked: int = 0
    graph_summary: StateGraphSummary | None = None
    package_dir: Path | None = None
    call_site_bindings: tuple[PromptCallSiteBinding, ...] = ()


class _ProbedAttrDict(dict[str, Any]):
    """Self-describing mapping for AST trial renders supporting `.attr`, `['attr']`, and `.model_dump()`."""

    def __init__(self, owner: str, initial: Mapping[str, Any] | None = None) -> None:
        super().__init__(initial or {})
        self.owner = owner

    def __getattr__(self, key: str) -> Any:
        if key.startswith("__") and key.endswith("__"):
            raise AttributeError(key)
        return self[key]

    def __missing__(self, key: str) -> str:
        placeholder = f"<{self.owner}.{key}>"
        self[key] = placeholder
        return placeholder

    def model_dump(self, **kwargs: Any) -> _ProbedAttrDict:
        del kwargs
        return _ProbedAttrDict(self.owner, self)


@dataclass(frozen=True, slots=True)
class _AstShapeProfile:
    undeclared: frozenset[str]
    loop_attrs: Mapping[str, set[str]]
    loop_tuples: Mapping[str, int]
    numeric_vars: frozenset[str]
    string_vars: frozenset[str]
    list_vars: frozenset[str]
    printed_vars: frozenset[str]
    filter_defaults: Mapping[str, Any]
    bool_flags: tuple[str, ...]
    attr_map: Mapping[str, _ProbedAttrDict]


_AST_SHAPE_CACHE: dict[tuple[int, str], _AstShapeProfile] = {}


def clear_cross_section_caches() -> None:
    """Release per-verification Jinja2 variable-shape caches."""
    _AST_SHAPE_CACHE.clear()


def render_call_site_cross_sections(
    *,
    workflow_obj: BaseWorkflow,
    workflow_name: str,
    task_path: Path,
    prompts_dirs: Sequence[Path],
    role_instances: Mapping[str, BaseAgent],
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    role_prefixes: Mapping[str, Sequence[str]],
    state_graphs: Sequence[StateGraphSummary],
    call_site_bindings: Sequence[PromptCallSiteBinding],
    companion_specs: Sequence[CompanionSidecarSpec] = (),
    uses_resident_coordinator: bool = True,
) -> tuple[tuple[PromptCrossSection, ...], list[str], list[str]]:
    """Render 100% unfolded prompt cross-sections bound to real call-site overrides & audit tools."""
    sections: list[PromptCrossSection] = []
    violations: list[str] = []
    advisories: list[str] = []

    step_meta: dict[str, tuple[str, tuple[str, ...]]] = {}
    for g in state_graphs:
        for st in g.steps:
            if st.template and not st.template.endswith("/system.j2"):
                step_meta[st.template] = (st.state, st.exit_tools)

    for role_name, agent in role_instances.items():
        sys_prompt = (getattr(agent, "system_prompt", None) or "").strip()
        if sys_prompt:
            r_schemas = role_schemas.get(role_name, {})
            v_list, a_list = audit_rendered_prompt_tool_drift(
                f"{workflow_name}::{role_name}::system_prompt",
                sys_prompt,
                r_schemas,
                workflow_all_role_schemas=role_schemas,
            )
            violations.extend(v_list)
            advisories.extend(a_list)
            sections.append(
                PromptCrossSection(
                    role_name=role_name,
                    template_name=f"{role_name.lower()}/system_prompt",
                    variant_label="live_agent_system_prompt",
                    step_name=None,
                    expected_tools=tuple(sorted(r_schemas)),
                    rendered_text=sys_prompt,
                )
            )

    skip_coord = (
        ()
        if uses_resident_coordinator
        else (
            "coordinator/system.j2",
            "coordinator/turn.j2",
            "coordinator/arbitrate_escalation.j2",
            "coordinator/review_checkpoint.j2",
            "coordinator/verify_closeout.j2",
        )
    )
    own_prefixes = {pfx for pfxs in role_prefixes.values() for pfx in pfxs}
    companion_only_prefixes = {
        pfx for c in companion_specs for pfx in c.prompt_prefixes if pfx not in own_prefixes
    }
    primary_include_prefixes: frozenset[str] | None = None
    if companion_only_prefixes:
        discovered_primary_prefixes = {
            (j2_path.relative_to(root).parts[0] if len(j2_path.relative_to(root).parts) > 1 else "")
            for root in prompts_dirs
            if Path(root).is_dir()
            for j2_path in Path(root).rglob("*.j2")
        }
        primary_include_prefixes = frozenset(discovered_primary_prefixes - companion_only_prefixes)

    sec, v_w, a_w = _render_template_roots(
        workflow_obj=workflow_obj,
        scope_name=workflow_name,
        task_path=task_path,
        roots=prompts_dirs,
        search_dirs=prompts_dirs,
        role_schemas=role_schemas,
        role_prefixes=role_prefixes,
        bindings=call_site_bindings,
        step_meta=step_meta,
        include_prefixes=primary_include_prefixes,
        skip_templates=skip_coord,
    )
    sections.extend(sec)
    violations.extend(v_w)
    advisories.extend(a_w)

    for comp in companion_specs:
        c_schemas = {comp.role_name: role_schemas.get(comp.role_name, {})}
        c_prefixes = {comp.role_name: comp.prompt_prefixes}
        c_steps: dict[str, tuple[str, tuple[str, ...]]] = {}
        if comp.graph_summary is not None:
            for st in comp.graph_summary.steps:
                if st.template and not st.template.endswith("/system.j2"):
                    c_steps[st.template] = (st.state, st.exit_tools)
        c_sec, c_v, c_a = _render_template_roots(
            workflow_obj=comp.sidecar_obj,
            scope_name=f"{workflow_name}[{comp.sidecar_name}]",
            task_path=task_path,
            roots=comp.prompts_dirs,
            search_dirs=comp.prompts_dirs,
            role_schemas=c_schemas,
            role_prefixes=c_prefixes,
            bindings=comp.call_site_bindings,
            step_meta=c_steps,
            include_prefixes=frozenset(comp.prompt_prefixes),
            skip_templates=(),
            all_role_schemas=role_schemas,
        )
        sections.extend(c_sec)
        violations.extend(c_v)
        advisories.extend(c_a)

    _check_orphan_registered_tools(
        workflow_name=workflow_name,
        role_schemas=role_schemas,
        state_graphs=state_graphs,
        sections=sections,
        bindings=(*call_site_bindings, *(b for c in companion_specs for b in c.call_site_bindings)),
        advisories=advisories,
    )

    return (
        tuple(sections),
        list(dict.fromkeys(violations)),
        list(dict.fromkeys(advisories)),
    )


def _render_template_roots(
    *,
    workflow_obj: BaseWorkflow,
    scope_name: str,
    task_path: Path,
    roots: Sequence[Path],
    search_dirs: Sequence[Path],
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    role_prefixes: Mapping[str, Sequence[str]],
    bindings: Sequence[PromptCallSiteBinding],
    step_meta: Mapping[str, tuple[str, tuple[str, ...]]],
    include_prefixes: frozenset[str] | None,
    skip_templates: Sequence[str],
    all_role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> tuple[list[PromptCrossSection], list[str], list[str]]:
    resolved_roots = tuple(Path(p).resolve() for p in roots if Path(p).is_dir())
    if not resolved_roots:
        return [], [], []
    env = get_cached_prompt_environment(search_dirs)
    prefix_to_role: dict[str, str] = {}
    for r_name, pfxs in role_prefixes.items():
        for pfx in pfxs:
            prefix_to_role[pfx] = r_name

    by_tpl: dict[str, list[PromptCallSiteBinding]] = defaultdict(list)
    for b in bindings:
        by_tpl[b.template_name].append(b)

    all_tools_flat: dict[str, Mapping[str, Any]] = {}
    for t_map in (all_role_schemas or role_schemas).values():
        all_tools_flat.update(t_map)

    sections: list[PromptCrossSection] = []
    violations: list[str] = []
    advisories: list[str] = []
    seen_tpls: set[str] = set()
    skip_set = set(skip_templates)

    for root in resolved_roots:
        for j2_path in sorted(root.rglob("*.j2")):
            rel_name = j2_path.relative_to(root).as_posix()
            if rel_name in seen_tpls or rel_name in skip_set or Path(rel_name).name.startswith("_"):
                continue
            pfx = rel_name.split("/", 1)[0] if "/" in rel_name else ""
            if include_prefixes is not None and pfx not in include_prefixes:
                continue
            seen_tpls.add(rel_name)

            tpl_bindings = by_tpl.get(rel_name, [])
            is_shared_common = pfx in ("common", "principles")
            role_name = (
                "Team"
                if is_shared_common
                else (
                    tpl_bindings[0].role_name
                    if tpl_bindings
                    else prefix_to_role.get(pfx, pfx or "Team")
                )
            )
            r_schemas = all_tools_flat if is_shared_common else role_schemas.get(role_name)
            st_name, st_tools = step_meta.get(rel_name, (None, ()))
            if st_name is None and tpl_bindings and tpl_bindings[0].step_name:
                st_name = tpl_bindings[0].step_name
            exp_tools = st_tools or (tuple(sorted(r_schemas)) if r_schemas else ())

            merged_overrides: dict[str, Any] = {}
            for b in tpl_bindings:
                merged_overrides.update(b.literal_overrides)
            call_loc = tpl_bindings[0].source_location if tpl_bindings else None

            shape = _get_ast_shape_profile(env, rel_name)
            variants: list[tuple[str, Mapping[str, Any]]] = [
                ("call_site_default", merged_overrides)
            ]
            probed_bools = [k for k in shape.bool_flags if k not in merged_overrides][:2]
            if probed_bools:
                alt = dict(merged_overrides)
                for bk in probed_bools:
                    target_truthy = not bool(shape.filter_defaults.get(bk, False))
                    if not target_truthy:
                        alt[bk] = False
                    elif bk in shape.loop_tuples:
                        width = shape.loop_tuples[bk]
                        alt[bk] = [tuple(f"<{bk}_{i}>" for i in range(1, width + 1))]
                    elif bk in shape.loop_attrs:
                        alt[bk] = _build_loop_placeholder(bk, shape.loop_attrs[bk])
                    elif bk in shape.attr_map:
                        alt[bk] = shape.attr_map[bk]
                    elif bk in shape.list_vars or bk.endswith(_LIST_ATTR_SUFFIXES):
                        alt[bk] = [f"<{bk}_item>"]
                    elif (
                        bk in shape.string_vars
                        or bk in shape.printed_vars
                        or bk.endswith(
                            (
                                *_STRING_VAR_SUFFIXES,
                                "_file",
                                "_dir",
                                "_directory",
                                "_feedback",
                                "_summary",
                                "_note",
                                "_text",
                            )
                        )
                    ):
                        alt[bk] = f"<{bk}>"
                    else:
                        alt[bk] = True
                variants.append(("alternate_branch", alt))

            rendered_default = ""
            for v_label, v_overrides in variants:
                try:
                    rendered = _render_bound_template(
                        env=env,
                        template_rel=rel_name,
                        workflow_obj=workflow_obj,
                        task_path=task_path,
                        role_schemas=r_schemas or {},
                        preferred_tools=st_tools,
                        overrides=v_overrides,
                    ).strip()
                except Exception as err:
                    if v_label == "call_site_default":
                        violations.append(
                            f"[{scope_name}::{rel_name} ({v_label})] Jinja2 render failed: {err}"
                        )
                    continue
                if v_label == "call_site_default":
                    rendered_default = rendered
                elif not rendered or rendered == rendered_default:
                    continue

                if r_schemas is not None and not is_shared_common:
                    v_list, a_list = audit_rendered_prompt_tool_drift(
                        f"{scope_name}::{rel_name}::{v_label}",
                        rendered,
                        r_schemas,
                        workflow_all_role_schemas=all_role_schemas or role_schemas,
                    )
                    violations.extend(v_list)
                    advisories.extend(a_list)
                sections.append(
                    PromptCrossSection(
                        role_name=role_name,
                        template_name=rel_name,
                        variant_label=v_label,
                        step_name=st_name,
                        expected_tools=exp_tools,
                        rendered_text=rendered,
                        call_site_location=call_loc,
                    )
                )
    return sections, violations, advisories


def _render_bound_template(
    *,
    env: Environment,
    template_rel: str,
    workflow_obj: BaseWorkflow,
    task_path: Path,
    role_schemas: Mapping[str, Any],
    preferred_tools: tuple[str, ...],
    overrides: Mapping[str, Any],
) -> str:
    """Render `template_rel` combining live `workflow_obj` runtime context, AST shapes, & call-site overrides."""
    shape = _get_ast_shape_profile(env, template_rel)
    sorted_tools = sorted(role_schemas)
    primary_pref = next(
        (
            t
            for t in preferred_tools
            if t.startswith(("complete_", "adopt_", "prepare_", "submit_"))
        ),
        None,
    )
    fallback_sub = next((t for t in sorted_tools if t.startswith("submit_")), "submit_action")
    submission_tool = primary_pref or (preferred_tools[0] if preferred_tools else fallback_sub)

    default_spend: dict[str, Any] = {"combined_cost_usd": 0.0, "combined_tokens": 0}
    has_combined = False
    for owner in (workflow_obj, getattr(workflow_obj, "attached_parent", None)):
        spend_fn = getattr(owner, "combined_spend_telemetry", None)
        if callable(spend_fn):
            with suppress(Exception):
                raw_s = spend_fn()
                if isinstance(raw_s, Mapping):
                    default_spend = dict(raw_s)
                    has_combined = True
                    break

    resolve_target_fn = getattr(workflow_obj, "resolve_target_session_dir", None)
    raw_target = resolve_target_fn() if callable(resolve_target_fn) else None
    telemetry_target = (
        raw_target.resolve()
        if isinstance(raw_target, Path) and raw_target.is_dir()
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
        "combined_spend_telemetry": default_spend if has_combined else None,
        "tool": submission_tool,
        "step_tool": submission_tool,
        "exploration_id": "0",
    }
    if "telemetry_header" in shape.undeclared:
        defaults["telemetry_header"] = build_zero_prose_telemetry_header(
            telemetry_target,
            wake_reasons=("scheduled_adaptive_checkin",),
        )
    if "inner_telemetry_header" in shape.undeclared:
        defaults["inner_telemetry_header"] = ""
        defaults["inner_session_directory"] = None

    context: dict[str, Any] = {}
    for var_name in shape.undeclared:
        if (
            not preferred_tools
            and var_name in {"tool", "step_tool"}
            and var_name in shape.filter_defaults
            and isinstance(shape.filter_defaults[var_name], str)
        ):
            context[var_name] = shape.filter_defaults[var_name]
        elif var_name in defaults:
            context[var_name] = defaults[var_name]
        elif var_name in {
            "knowledge_store",
            "session_knowledge",
            "mounted_knowledge",
            "shared_docs",
            "shared_cache",
            "reference_sessions",
        } and hasattr(workflow_obj, var_name):
            context[var_name] = getattr(workflow_obj, var_name)
        elif var_name in shape.filter_defaults and isinstance(
            shape.filter_defaults[var_name], (str, int, float, bool)
        ):
            context[var_name] = shape.filter_defaults[var_name]
        elif var_name.endswith("_tool"):
            pfx = var_name.removesuffix("_tool")
            context[var_name] = next(
                (t for t in sorted_tools if t.startswith(f"{pfx}_")),
                next((t for t in sorted_tools if pfx in t), submission_tool),
            )
        elif var_name in shape.loop_tuples:
            width = shape.loop_tuples[var_name]
            context[var_name] = [tuple(f"<{var_name}_{i}>" for i in range(1, width + 1))]
        elif var_name in shape.loop_attrs:
            context[var_name] = _build_loop_placeholder(var_name, shape.loop_attrs[var_name])
        elif var_name in shape.attr_map:
            context[var_name] = shape.attr_map[var_name]
        elif var_name in shape.numeric_vars or var_name.endswith(
            ("_number", "_count", "_index", "_rounds", "_streak", "_total")
        ):
            context[var_name] = 1
        elif var_name in shape.list_vars or var_name.endswith(_LIST_ATTR_SUFFIXES):
            context[var_name] = [f"<{var_name}_item>"]
        elif (
            var_name in shape.string_vars
            or var_name in shape.printed_vars
            or var_name.endswith(_STRING_VAR_SUFFIXES)
        ):
            context[var_name] = f"<{var_name}>"
        else:
            context[var_name] = []

    for k, v in overrides.items():
        if k.endswith(("_path", "_file", "_dir", "_directory")) and isinstance(v, str):
            context[k] = Path(v)
        else:
            context[k] = v

    render_fn = getattr(workflow_obj, "render_role_prompt", None)
    render_owner = (
        getattr(render_fn.__func__, "__qualname__", "").split(".", 1)[0]
        if callable(render_fn) and hasattr(render_fn, "__func__")
        else ""
    )
    if callable(render_fn) and render_owner not in _STANDARD_RENDER_METHOD_OWNERS:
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
    for opt_attr in (
        "knowledge_store",
        "session_knowledge",
        "mounted_knowledge",
        "overview_report_path",
        "frontier_brief_path",
    ):
        if hasattr(workflow_obj, opt_attr):
            merged[opt_attr] = getattr(workflow_obj, opt_attr)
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


def _get_ast_shape_profile(env: Environment, template_rel: str) -> _AstShapeProfile:
    cache_key = (id(env), template_rel)
    if (cached := _AST_SHAPE_CACHE.get(cache_key)) is not None:
        return cached

    chain = collect_template_chain_asts(env, template_rel)
    undeclared: set[str] = (
        set().union(*(meta.find_undeclared_variables(t) for t in chain)) if chain else set()
    )
    loop_attrs: dict[str, set[str]] = {}
    loop_tuples: dict[str, int] = {}
    numeric_vars: set[str] = set()
    string_vars: set[str] = set()
    list_vars: set[str] = set()
    sliced_chains: set[tuple[str, ...]] = set()
    printed_vars: set[str] = set()
    filter_defaults: dict[str, Any] = {}
    bool_flags: list[str] = []
    method_calls: set[tuple[str, str, bool]] = set()
    attr_map: dict[str, _ProbedAttrDict] = {}

    def _ensure_owner(owner: str) -> _ProbedAttrDict:
        existing = attr_map.get(owner)
        if existing is None:
            existing = _ProbedAttrDict(owner)
            attr_map[owner] = existing
        return existing

    for tree in chain:
        for out_node in tree.find_all(jnodes.Output):
            for ch in out_node.nodes:
                if isinstance(ch, jnodes.Name):
                    printed_vars.add(ch.name)
        for if_node in tree.find_all(jnodes.If):
            if isinstance(if_node.test, jnodes.Name):
                bool_flags.append(if_node.test.name)
            elif isinstance(if_node.test, jnodes.Not) and isinstance(
                if_node.test.node, jnodes.Name
            ):
                bool_flags.append(if_node.test.node.name)
        for call_node in tree.find_all(jnodes.Call):
            if isinstance(call_node.node, jnodes.Getattr) and isinstance(
                call_node.node.node, jnodes.Name
            ):
                is_iter = any(
                    isinstance(fn.iter, jnodes.Call) and fn.iter is call_node
                    for fn in tree.find_all(jnodes.For)
                )
                method_calls.add((call_node.node.node.name, call_node.node.attr, is_iter))
        for fn in tree.find_all(jnodes.For):
            _record_for_shape(tree, fn, _ensure_owner, loop_tuples, loop_attrs)
        for gi in tree.find_all(jnodes.Getitem):
            if isinstance(gi.arg, jnodes.Slice):
                if isinstance(gi.node, jnodes.Name):
                    list_vars.add(gi.node.name)
                elif isinstance(gi.node, jnodes.Getattr):
                    parts = _getattr_parts(gi.node)
                    if parts:
                        sliced_chains.add(parts)
        for node in tree.find_all(
            (jnodes.Getattr, jnodes.Filter, jnodes.Mod, jnodes.Compare, jnodes.Add)
        ):
            if isinstance(node, jnodes.Getattr):
                _record_getattr_shape(node, _ensure_owner, sliced_chains)
            elif isinstance(node, jnodes.Filter):
                if node.name == "list":
                    t_expr = (
                        node.node.node
                        if isinstance(node.node, jnodes.Filter) and node.node.name == "default"
                        else node.node
                    )
                    if isinstance(t_expr, jnodes.Name):
                        list_vars.add(t_expr.name)
                    elif isinstance(t_expr, jnodes.Getattr):
                        parts = _getattr_parts(t_expr)
                        if parts:
                            sliced_chains.add(parts)
                if isinstance(node.node, jnodes.Name):
                    vn = node.node.name
                    if (
                        node.name in ("default", "d")
                        and node.args
                        and isinstance(node.args[0], jnodes.Const)
                    ):
                        val = node.args[0].value
                        filter_defaults.setdefault(vn, val)
                        if isinstance(val, bool) and vn != "allow_remote_pr_actions":
                            bool_flags.append(vn)
                        elif isinstance(val, (int, float)) and not isinstance(val, bool):
                            numeric_vars.add(vn)
                    elif node.name in {"round", "int", "float", "abs"}:
                        numeric_vars.add(vn)
                    elif node.name in {"join", "list"}:
                        list_vars.add(vn)
                        loop_attrs.setdefault(vn, set())
            elif (
                isinstance(node, jnodes.Compare)
                and isinstance(node.expr, jnodes.Name)
                and any(
                    isinstance(op.expr, jnodes.Const) and isinstance(op.expr.value, (int, float))
                    for op in node.ops
                )
            ):
                numeric_vars.add(node.expr.name)
            elif isinstance(node, jnodes.Add):
                if (
                    isinstance(node.left, jnodes.Name)
                    and isinstance(node.right, jnodes.Const)
                    and isinstance(node.right.value, (int, float))
                ):
                    numeric_vars.add(node.left.name)
                elif (
                    isinstance(node.right, jnodes.Name)
                    and isinstance(node.left, jnodes.Const)
                    and isinstance(node.left.value, (int, float))
                ):
                    numeric_vars.add(node.right.name)
            elif isinstance(node, jnodes.Mod) and isinstance(node.right, jnodes.Name):
                string_vars.add(node.right.name)

    for owner, m_name, is_iter in method_calls:
        owner_d = _ensure_owner(owner)
        owner_d[m_name] = _make_probed_method(owner, m_name, is_iter, owner_d)

    profile = _AstShapeProfile(
        undeclared=frozenset(undeclared),
        loop_attrs=loop_attrs,
        loop_tuples=loop_tuples,
        numeric_vars=frozenset(numeric_vars),
        string_vars=frozenset(string_vars),
        list_vars=frozenset(list_vars),
        printed_vars=frozenset(printed_vars),
        filter_defaults=filter_defaults,
        bool_flags=tuple(dict.fromkeys(bool_flags)),
        attr_map=attr_map,
    )
    _AST_SHAPE_CACHE[cache_key] = profile
    return profile


def _record_for_shape(
    tree: jnodes.Template,
    for_node: jnodes.For,
    ensure_owner: Callable[[str], _ProbedAttrDict],
    loop_tuples: dict[str, int],
    loop_attrs: dict[str, set[str]],
) -> None:
    if isinstance(for_node.iter, jnodes.Getattr) and isinstance(for_node.iter.node, jnodes.Name):
        o_name = for_node.iter.node.name
        i_attr = for_node.iter.attr
        t_name = for_node.target.name if isinstance(for_node.target, jnodes.Name) else None
        sub_attrs = {
            sub.attr
            for sub in tree.find_all(jnodes.Getattr)
            if t_name and isinstance(sub.node, jnodes.Name) and sub.node.name == t_name
        }
        if sub_attrs:
            sample: dict[str, Any] = {}
            for a in sub_attrs:
                if a == "metric":
                    sample[a] = "score"
                elif a == "direction":
                    sample[a] = "higher"
                elif a in {"value", "expected_value"}:
                    sample[a] = 1
                else:
                    sample[a] = f"<{a}>"
            ensure_owner(o_name)[i_attr] = [sample]
        else:
            ensure_owner(o_name)[i_attr] = [f"<{o_name}.{i_attr}>"]
    elif isinstance(for_node.iter, jnodes.Name):
        if isinstance(for_node.target, jnodes.Tuple):
            loop_tuples[for_node.iter.name] = len(for_node.target.items)
        elif isinstance(for_node.target, jnodes.Name):
            t_name = for_node.target.name
            direct = {
                sub.attr
                for sub in tree.find_all(jnodes.Getattr)
                if isinstance(sub.node, jnodes.Name) and sub.node.name == t_name
            }
            nested = {
                f"{sub.node.attr}.{sub.attr}"
                for sub in tree.find_all(jnodes.Getattr)
                if isinstance(sub.node, jnodes.Getattr)
                and isinstance(sub.node.node, jnodes.Name)
                and sub.node.node.name == t_name
            }
            loop_attrs[for_node.iter.name] = direct | nested


def _getattr_parts(node: jnodes.Getattr) -> tuple[str, ...]:
    parts: list[str] = []
    cur: Any = node
    while isinstance(cur, jnodes.Getattr):
        parts.append(cur.attr)
        cur = cur.node
    return (cur.name, *reversed(parts)) if isinstance(cur, jnodes.Name) else ()


def _record_getattr_shape(
    node: jnodes.Getattr,
    ensure_owner: Callable[[str], _ProbedAttrDict],
    sliced_chains: set[tuple[str, ...]],
) -> None:
    chain = _getattr_parts(node)
    if not chain:
        return
    cur_map: dict[str, Any] = ensure_owner(chain[0])
    for depth, part in enumerate(chain[1:-1], start=1):
        if not isinstance(cur_map.get(part), dict):
            cur_map[part] = _ProbedAttrDict(".".join(chain[: depth + 1]))
        cur_map = cur_map[part]
    leaf = chain[-1]
    if leaf in {"cost", "budget", "line", "revision", "number"} or leaf.endswith(
        ("_number", "_count", "_index", "_rounds", "_streak", "_total")
    ):
        leaf_def: Any = 1
    elif chain in sliced_chains or leaf.endswith(_LIST_ATTR_SUFFIXES):
        leaf_def = [f"<{'_'.join(chain)}_item>"]
    elif leaf == "resolve":
        resolved_stub = Path(f"/sandbox/{'_'.join(chain[:-1])}")

        def _resolve_stub() -> Path:
            return resolved_stub

        leaf_def = _resolve_stub
    else:
        leaf_def = f"<{'_'.join(chain)}>"
    if chain in sliced_chains and isinstance(cur_map.get(leaf), str):
        cur_map[leaf] = leaf_def
    else:
        cur_map.setdefault(leaf, leaf_def)


def _make_probed_method(
    owner_label: str,
    method_label: str,
    is_iterable: bool,
    owner_dict: Mapping[str, Any],
) -> Callable[..., Any]:
    def _probed(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        if method_label == "resolve":
            return Path(f"/sandbox/{owner_label}")
        if is_iterable:
            return [f"<{owner_label}.{method_label}>"]
        snap = {k: v for k, v in owner_dict.items() if not callable(v)}
        return defaultdict(lambda: ["score"], snap)

    return _probed


def _build_loop_placeholder(var_name: str, attr_paths: set[str]) -> list[Any]:
    entry: dict[str, Any] = _ProbedAttrDict(f"{var_name}_item")
    for ap in sorted(attr_paths, key=lambda item: ("." not in item, item)):
        if "." in ap:
            top_k, sub_k = ap.split(".", 1)
            if not isinstance(entry.get(top_k), dict):
                entry[top_k] = _ProbedAttrDict(top_k)
            entry[top_k][sub_k] = f"<{top_k}.{sub_k}>"
        elif ap in {"cost", "budget", "line", "revision", "number"} or ap.endswith(
            ("_number", "_count", "_index", "_rounds", "_streak", "_total")
        ):
            entry.setdefault(ap, 1)
        elif ap == "target_modules":
            entry.setdefault(ap, ["module.py"])
        elif ap.endswith(_LIST_ATTR_SUFFIXES):
            entry.setdefault(ap, [f"<{ap}_item>"])
        else:
            entry.setdefault(ap, f"<{ap}>")
    return [entry] if attr_paths else [f"<{var_name}_item>"]


def _check_orphan_registered_tools(
    *,
    workflow_name: str,
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    state_graphs: Sequence[StateGraphSummary],
    sections: Sequence[PromptCrossSection],
    bindings: Sequence[PromptCallSiteBinding],
    advisories: list[str],
) -> None:
    gate_tools = {t for g in state_graphs for st in g.steps for t in st.exit_tools}
    text_by_role: dict[str, list[str]] = defaultdict(list)
    for sec in sections:
        text_by_role[sec.role_name].append(sec.rendered_text)
    for b in bindings:
        for v in b.literal_overrides.values():
            if isinstance(v, str):
                text_by_role[b.role_name].append(v)

    for role_name, schemas in sorted(role_schemas.items()):
        corpus = "\n".join((*text_by_role.get(role_name, ()), *text_by_role.get("Team", ())))
        if not corpus:
            continue
        for tool_name in sorted(schemas):
            if tool_name in gate_tools or tool_name in _PLATFORM_RUNTIME_TOOLS:
                continue
            if tool_name not in corpus:
                advisories.append(
                    f"[{workflow_name}::{role_name}] Registered MCP tool `{tool_name}` is never "
                    "referenced in any rendered prompt or dynamic call-site variable of this role."
                )


# ---------------------------------------------------------------------------
# Turn 1..4 Continuous-Window Prompt Byte Growth Profiler
# ---------------------------------------------------------------------------


def profile_continuous_window_growth(
    *,
    workflow_obj: BaseWorkflow,
    workflow_name: str,
    task_path: Path,
    prompts_dirs: Sequence[Path],
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    call_site_bindings: Sequence[PromptCallSiteBinding],
    role_lifecycles: Sequence[RoleLifecycleSummary],
) -> tuple[tuple[ContinuousWindowByteProfile, ...], list[str], list[str]]:
    """Simulate Turn 1..4 prompt byte growth on continuous-window role templates."""
    resolved = tuple(Path(p).resolve() for p in prompts_dirs if Path(p).is_dir())
    if not resolved or not call_site_bindings:
        return (), [], []
    env = get_cached_prompt_environment(resolved)
    cont_by_role: dict[str, ConversationContinuityKind] = {
        lc.role_name: lc.continuity_kind for lc in role_lifecycles
    }

    profiles: list[ContinuousWindowByteProfile] = []
    violations: list[str] = []
    advisories: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for b in call_site_bindings:
        pair = (b.role_name, b.template_name)
        if pair in seen_pairs or Path(b.template_name).name in ("system.j2", "_shared.j2"):
            continue
        if b.template_name.startswith(("common/", "principles/")):
            continue
        cont = cont_by_role.get(b.role_name, "continuous_session_resident")
        if cont in (
            "per_invocation_blind_reset",
            "ephemeral_subagent",
            "unconditional_per_turn_reset",
        ):
            continue
        seen_pairs.add(pair)

        r_schemas = role_schemas.get(b.role_name, {})
        turn_texts: list[str] = []
        turn_sizes: list[int] = []
        for turn_idx in (1, 2, 3, 4):
            t_overrides = dict(b.literal_overrides)
            for k in b.passed_keys:
                low = k.lower()
                if low in ("turn", "turn_index", "turn_number", "round_index", "step_index"):
                    t_overrides[k] = turn_idx
                elif "first_turn" in low or "is_cold_start" in low or "is_initial" in low:
                    t_overrides[k] = turn_idx == 1
                elif "compaction_reanchor_due" in low:
                    t_overrides.setdefault(k, False)
            for sticky_key in b.sticky_true_booleans:
                t_overrides[sticky_key] = True
            for guard_key in b.negated_latch_guards:
                t_overrides[guard_key] = turn_idx == 1
            with suppress(Exception):
                txt = _render_bound_template(
                    env=env,
                    template_rel=b.template_name,
                    workflow_obj=workflow_obj,
                    task_path=task_path,
                    role_schemas=r_schemas,
                    preferred_tools=(),
                    overrides=t_overrides,
                ).strip()
                turn_texts.append(txt)
                turn_sizes.append(len(txt.encode("utf-8")))

        if len(turn_sizes) != 4:
            continue

        t2_paras = {p.strip() for p in turn_texts[1].split("\n\n") if len(p.strip()) >= 80}
        t3_paras = {p.strip() for p in turn_texts[2].split("\n\n") if len(p.strip()) >= 80}
        t4_paras = {p.strip() for p in turn_texts[3].split("\n\n") if len(p.strip()) >= 80}
        repeated_bytes = sum(len(p.encode("utf-8")) for p in (t2_paras & t3_paras & t4_paras))

        sticky_delta_bytes = 0
        if b.sticky_true_booleans:
            off_ov = dict(b.literal_overrides)
            on_ov = dict(b.literal_overrides)
            for sk in b.sticky_true_booleans:
                off_ov[sk] = False
                on_ov[sk] = True
            with suppress(Exception):
                off_b = len(
                    _render_bound_template(
                        env=env,
                        template_rel=b.template_name,
                        workflow_obj=workflow_obj,
                        task_path=task_path,
                        role_schemas=r_schemas,
                        preferred_tools=(),
                        overrides=off_ov,
                    )
                    .strip()
                    .encode("utf-8")
                )
                on_b = len(
                    _render_bound_template(
                        env=env,
                        template_rel=b.template_name,
                        workflow_obj=workflow_obj,
                        task_path=task_path,
                        role_schemas=r_schemas,
                        preferred_tools=(),
                        overrides=on_ov,
                    )
                    .strip()
                    .encode("utf-8")
                )
                sticky_delta_bytes = max(0, on_b - off_b)

        profiles.append(
            ContinuousWindowByteProfile(
                role_name=b.role_name,
                template_name=b.template_name,
                source_location=b.source_location,
                continuity_kind=cont,
                turn_bytes=(turn_sizes[0], turn_sizes[1], turn_sizes[2], turn_sizes[3]),
                repeated_static_bytes=repeated_bytes,
                sticky_uncompacted_keys=b.sticky_true_booleans,
            )
        )

        if (
            sticky_delta_bytes > _STICKY_STATIC_VIOLATION_BYTES
            and cont != "continuous_with_watermark_rotation"
        ):
            violations.append(
                f"[{workflow_name}::{b.template_name}] ({b.source_location}) Continuous role "
                f"`{b.role_name}` passes sticky-True flag(s) `{list(b.sticky_true_booleans)}` "
                f"re-injecting {sticky_delta_bytes:,} B (> {_STICKY_STATIC_VIOLATION_BYTES:,} B) of "
                "uncompacted static prose on every Turn 2+ without watermark rotation."
            )
        elif repeated_bytes > 8_192 and cont != "continuous_with_watermark_rotation":
            advisories.append(
                f"[{workflow_name}::{b.template_name}] Continuous role `{b.role_name}` repeats "
                f"{repeated_bytes:,} B of identical static instructions across Turns 2..4."
            )
    return tuple(profiles), violations, advisories


def build_prompt_growth_markdown(
    workflow_name: str,
    profiles: Sequence[ContinuousWindowByteProfile],
) -> str:
    """Format `cross_sections/prompt_growth.md` summarizing Turn 1..4 continuous-window bytes."""
    lines = [
        f"# Continuous-Window Prompt Byte Growth Profile (`{workflow_name}`)",
        "",
        "| Role | Template | Call Site | Continuity | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Repeated Static (T2..4) | Sticky Flags |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    if not profiles:
        lines.append("| (none) | — | — | — | 0 B | 0 B | 0 B | 0 B | 0 B | — |")
    else:
        for p in profiles:
            t1, t2, t3, t4 = p.turn_bytes
            sticky = ", ".join(f"`{k}`" for k in p.sticky_uncompacted_keys) or "—"
            lines.append(
                f"| `{p.role_name}` | `{p.template_name}` | `{p.source_location}` | "
                f"`{p.continuity_kind}` | {t1:,} B | {t2:,} B | {t3:,} B | {t4:,} B | "
                f"{p.repeated_static_bytes:,} B | {sticky} |"
            )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Zero-Touch `--reference` SQLite/WAL Sandbox Snapshot & Context Collector
# ---------------------------------------------------------------------------


def snapshot_reference_reality_in_sandbox(
    reference_dir: Path,
    sandbox_tmp_dir: Path,
) -> tuple[ReferenceRealitySnapshot, list[str], list[str]]:
    """Inspect `--reference` by copying SQLite + WAL/SHM into `sandbox_tmp_dir` without touching source."""
    resolved_ref = reference_dir.expanduser().resolve()
    violations: list[str] = []
    advisories: list[str] = []

    recorded_wf: str | None = None
    for meta_rel in ("runtime/workflow.json", "runtime/session.json", "session.json"):
        meta_path = resolved_ref / meta_rel
        if meta_path.is_file():
            with suppress(OSError, json.JSONDecodeError):
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    wf_val = (
                        payload.get("workflow_spec")
                        or payload.get("workflow_name")
                        or payload.get("workflow")
                    )
                    if isinstance(wf_val, str) and wf_val.strip():
                        recorded_wf = wf_val.strip()
                        break

    switch_target: str | None = None
    switch_file = resolved_ref / "runtime" / ".workflow-switch"
    if switch_file.is_file():
        with suppress(OSError):
            raw_sw = switch_file.read_text(encoding="utf-8").strip()
            if raw_sw:
                try:
                    sw_json = json.loads(raw_sw)
                    if isinstance(sw_json, dict):
                        switch_target = str(
                            sw_json.get("workflow_dir") or sw_json.get("target") or raw_sw
                        )
                except json.JSONDecodeError:
                    switch_target = raw_sw

    src_db = resolved_ref / "explorations" / "lineage.sqlite3"
    if not src_db.is_file():
        for alt_rel in ("lineage.sqlite3", "runtime/lineage.sqlite3"):
            alt = resolved_ref / alt_rel
            if alt.is_file():
                src_db = alt
                break

    has_db = src_db.is_file()
    total_nodes = mature_nodes = failed_nodes = in_prog_nodes = 0
    best_id: str | None = None
    best_metric: str | None = None
    recent_summary = ""

    if has_db:
        db_sandbox = sandbox_tmp_dir / "ref_db_copy"
        db_sandbox.mkdir(parents=True, exist_ok=True)
        dst_db = db_sandbox / "lineage.sqlite3"
        shutil.copy2(src_db, dst_db)
        for suffix in ("-wal", "-shm"):
            side_file = Path(f"{src_db}{suffix}")
            if side_file.is_file():
                shutil.copy2(side_file, Path(f"{dst_db}{suffix}"))

        try:
            with sqlite3.connect(dst_db) as conn:
                conn.row_factory = sqlite3.Row
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                node_table = next(
                    (
                        t
                        for t in ("explorations", "nodes", "lineage_nodes", "candidates")
                        if t in tables
                    ),
                    None,
                )
                if node_table:
                    cols = {
                        r[1] for r in conn.execute(f"PRAGMA table_info({node_table})").fetchall()
                    }
                    status_col = (
                        "status" if "status" in cols else ("state" if "state" in cols else None)
                    )
                    id_col = next(
                        (c for c in ("exploration_id", "node_id", "id") if c in cols), None
                    )
                    rows = conn.execute(f"SELECT * FROM {node_table}").fetchall()
                    total_nodes = len(rows)
                    recent_statuses: list[str] = []
                    for r in rows:
                        st = str(r[status_col] or "").lower() if status_col else ""
                        if st == "mature":
                            mature_nodes += 1
                            if best_id is None and id_col:
                                best_id = str(r[id_col])
                                for m_col in ("primary_metric", "score", "metrics_json"):
                                    if m_col in cols and r[m_col] is not None:
                                        best_metric = str(r[m_col])[:64]
                                        break
                        elif st in (
                            "failed",
                            "error",
                            "aborted",
                            "rejected",
                            "invalidated",
                            "abandoned",
                        ):
                            failed_nodes += 1
                        elif st in (
                            "running",
                            "in_progress",
                            "pending",
                            "evaluating",
                            "draft",
                            "exploring",
                        ):
                            in_prog_nodes += 1
                        if st and id_col:
                            recent_statuses.append(f"{r[id_col]}:{st}")
                    if recent_statuses:
                        recent_summary = ", ".join(recent_statuses[-5:])
        except sqlite3.Error as err:
            violations.append(f"[reference::{resolved_ref.name}] Corrupt `lineage.sqlite3`: {err}")

    shared_dir = resolved_ref / "shared"
    shared_files: list[str] = []
    py_syntax_errors: list[str] = []
    if shared_dir.is_dir():
        for file_path in sorted(shared_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(shared_dir)
            if any(part in _EXCLUDED_SHARED_DIRS for part in rel.parts):
                continue
            rel_posix = rel.as_posix()
            shared_files.append(rel_posix)
            if file_path.suffix == ".py":
                try:
                    ast.parse(file_path.read_text(encoding="utf-8"), filename=rel_posix)
                except (SyntaxError, UnicodeDecodeError) as err:
                    msg = f"`shared/{rel_posix}` failed Python AST parse: {err}"
                    py_syntax_errors.append(msg)
                    violations.append(f"[reference::{resolved_ref.name}] {msg}")

    kb_dir = resolved_ref / "knowledge"
    kb_count = (
        sum(1 for p in kb_dir.rglob("*.md") if p.is_file() and p.name != "index.md")
        if kb_dir.is_dir()
        else 0
    )

    snapshot = ReferenceRealitySnapshot(
        reference_dir=resolved_ref,
        recorded_workflow=recorded_wf,
        has_lineage_db=has_db,
        total_nodes=total_nodes,
        mature_nodes=mature_nodes,
        terminal_failures=failed_nodes,
        in_progress_nodes=in_prog_nodes,
        best_mature_node_id=best_id,
        best_mature_primary_metric=best_metric,
        recent_retired_window_summary=recent_summary,
        shared_files=tuple(shared_files),
        shared_python_syntax_errors=tuple(py_syntax_errors),
        knowledge_entries_count=kb_count,
        active_workflow_switch_target=switch_target,
    )
    return snapshot, violations, advisories


def collect_check_context_documents(
    *,
    task_path: Path | None,
    task_text: str | None,
    reference_dir: Path | None,
) -> tuple[ContextDocument, ...]:
    """Collect `--task` and text files from `--reference` (`shared/`, `knowledge/`) for mounting."""
    docs: list[ContextDocument] = []
    if task_text:
        resolved_task = task_path.expanduser().resolve() if task_path else Path("<inline-task>")
        raw_bytes = len(task_text.encode("utf-8"))
        docs.append(
            ContextDocument(
                category="task",
                title=f"Task :: {resolved_task.name}",
                path=resolved_task,
                content=task_text,
                byte_size=raw_bytes,
                line_count=len(task_text.splitlines()),
                priority_rank=0,
            )
        )

    if reference_dir is not None:
        resolved_ref = reference_dir.expanduser().resolve()
        for sub_name, base_rank in (("shared", 2), ("knowledge", 4)):
            sub_dir = resolved_ref / sub_name
            if not sub_dir.is_dir():
                continue
            for fp in sorted(sub_dir.rglob("*")):
                if not fp.is_file() or fp.suffix.lower() in _BINARY_SUFFIXES:
                    continue
                rel = fp.relative_to(sub_dir)
                if any(part in _EXCLUDED_SHARED_DIRS for part in rel.parts):
                    continue
                rel_posix = rel.as_posix()
                content, b_size, l_count, clipped = _read_bounded_utf8(
                    fp, _MAX_SINGLE_DOCUMENT_BYTES
                )
                rank = (
                    1
                    if fp.name in ("index.md", "operator_intent.md", "target_profile.md")
                    else base_rank
                )
                docs.append(
                    ContextDocument(
                        category="reference",
                        title=f"Ref ({resolved_ref.name}) :: {sub_name}/{rel_posix}",
                        path=fp,
                        content=content,
                        byte_size=b_size,
                        line_count=l_count,
                        clipped=clipped,
                        priority_rank=rank,
                    )
                )
    docs.sort(key=lambda d: (d.priority_rank, d.title))
    return tuple(docs)


def _read_bounded_utf8(path: Path, max_bytes: int) -> tuple[str, int, int, bool]:
    raw = path.read_bytes()
    b_size = len(raw)
    txt = raw.decode("utf-8", errors="replace")
    l_count = len(txt.splitlines())
    if b_size <= max_bytes:
        return txt, b_size, l_count, False
    half = max_bytes // 2
    head = raw[:half].decode("utf-8", errors="replace")
    tail = raw[-half:].decode("utf-8", errors="replace")
    omitted = b_size - 2 * half
    return (
        f"{head}\n\n... [omitted {omitted:,} middle bytes of {b_size:,} B] ...\n\n{tail}",
        b_size,
        l_count,
        True,
    )
