# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-magic Python AST and Pydantic introspection of workflow control loops and Def-Use dataflows.

Indexes each `.py` module in a single O(|AST|) pass (cached by `(mtime_ns, size)`) and extracts
three structural intermediate representations without executing workflow turns, without domain
keywords, and without arbitrary numeric thresholds:
  1. `RoleLifecycleSummary`: conversation continuity (`continuous_watermark_rotated`,
     `unconditional_per_turn_reset`, `per_invocation_blind_reset`, `conditional_fault_reset`),
     preemption primitives, concurrency drivers, and Pydantic cadence parameters.
  2. `WakeupSubscriptionFact` & `wakeup_overlaps`: per-controller timer, pulse, progress-delta,
     peer-controller, and stall-streak triggers plus cross-layer resonance/cascade overlaps.
  3. `ArtifactDataflowEdge`: cross-state Def-Use chains across `.j2` templates, Python prompt
     builders (`verify_publication_batch`, `build_zero_prose_telemetry_header`), shared Stigmergy
     files, pool metric schemas, and workflow `validate_*` hooks.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from jinja2 import TemplateError, meta
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from forersi.workflow_runtimes import inflight_pulse, session_monitor, telemetry_header
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.experiment_report import MetricTarget
from forersi.workflow_runtimes.exploration_pool import lineage_queries
from forersi.workflow_runtimes.state_graph import StateGraph

from .models import (
    ArtifactDataflowEdge,
    ArtifactValidationStrength,
    CadenceParameterFact,
    ConversationContinuityKind,
    RoleLifecycleSummary,
    WakeupSubscriptionFact,
)
from .schema_and_ast import collect_template_chain_asts, get_cached_prompt_environment

__all__ = [
    "OrchestrationIrReport",
    "WorkflowIntrospectionUnit",
    "extract_orchestration_ir",
    "infer_role_continuity_policy",
]

TURN_EXECUTION_METHODS: frozenset[str] = frozenset(
    {
        "ask",
        "request_submission",
        "run_resilient_checker_turn",
        "run_unstructured_turn",
    }
)
ROTATION_METHODS: frozenset[str] = frozenset(
    {
        "poll_operator_confirmed_rotation",
        "rotate_conversation_if_needed",
        "rotate_lead_if_needed",
    }
)
PREEMPTION_METHODS: frozenset[str] = frozenset(
    {
        "deliver_agent_notice",
        "kick_and_respawn",
        "preempt_and_steer",
        "replace_inner_watchdog",
    }
)
FAULT_GUARD_TOKENS: tuple[str, ...] = (
    "approved",
    "bloat",
    "error",
    "fail",
    "fault",
    "invalid",
    "kick",
    "premise",
    "reject",
    "reset_reason",
    "reset_reasons",
)
CADENCE_FIELD_TOKENS: tuple[str, ...] = (
    "_sec",
    "_seconds",
    "expected_delta_evidence",
    "horizon_mode",
    "min_error_streak",
    "min_unprobed_",
    "streak_watermark",
    "verification_horizon",
    "wake_after_",
)
VALIDATION_HOOK_SPECS: tuple[tuple[str, str], ...] = (
    ("validate_direction_submission", "submit_exploration_item"),
    ("validate_exploration_submission", "submit_exploration_update"),
    ("validate_experiment_report", "submit_experiment_report"),
    ("validate_conclusion_submission", "submit_next_action"),
)
TRACKED_SHARED_FILENAMES: frozenset[str] = frozenset(
    {
        "experiment_runbook.md",
        "operator_intent.md",
        "reference_landmarks.json",
        "research_corpus.md",
        "target_profile.md",
    }
)


@dataclass(frozen=True, slots=True)
class IndexedWakeupCall:
    """Pre-indexed wakeup wait call or signal poll inside a function body."""

    kind: str
    lineno: int
    kwargs_repr: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class IndexedFunctionSummary:
    """Single-pass O(1) indexed summary of one Python function or method AST."""

    display_path: str
    class_name: str | None
    func_name: str
    lineno: int
    param_text_lower: str
    arg_names_lower: tuple[str, ...]
    names_lower: frozenset[str]
    attributes_loaded: frozenset[str]
    string_constants: frozenset[str]
    called_methods: frozenset[str]
    called_names: frozenset[str]
    turn_receivers_lower: frozenset[str]
    reset_sites: tuple[str, ...]
    rotation_sites: tuple[str, ...]
    has_unconditional_loop_reset: bool
    has_turn_while_loop: bool
    is_noop_validator: bool
    has_raise: bool
    wakeup_events: tuple[IndexedWakeupCall, ...]


@dataclass(frozen=True, slots=True)
class FunctionCallChainTokens:
    """Symbols, attributes, literals, and module constants reachable via intra-module callees."""

    root_location: str
    visited_functions: tuple[IndexedFunctionSummary, ...]
    tokens: frozenset[str]
    attributes_lower: frozenset[str]
    names_lower: frozenset[str]
    string_constants: frozenset[str]


@dataclass(frozen=True, slots=True)
class ParsedModuleRecord:
    """Cached single-pass AST index for one `.py` source module."""

    path: Path
    display_path: str
    mtime_ns: int
    size: int
    functions: tuple[IndexedFunctionSummary, ...]
    functions_by_name: Mapping[str, tuple[IndexedFunctionSummary, ...]]
    class_field_lines: Mapping[tuple[str, str], int]
    method_call_sites: Mapping[str, tuple[str, ...]]
    preemption_sites: tuple[tuple[str, str], ...]
    single_event_downshift_sites: tuple[str, ...]
    markdown_literals: frozenset[str]
    module_constants: Mapping[str, frozenset[str]]


@dataclass(frozen=True, slots=True)
class WorkflowIntrospectionUnit:
    """One instantiated sandbox workflow (outer, inner, or companion sidecar) for IR analysis."""

    layer_label: str
    workflow_name: str
    workflow_obj: BaseWorkflow
    package_dir: Path | None
    prompts_dirs: tuple[Path, ...]
    state_graphs: tuple[StateGraph[Any], ...]
    role_instances: Mapping[str, BaseAgent]
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]]


@dataclass(frozen=True, slots=True)
class OrchestrationIrReport:
    """Aggregated control-loop IR facts, Def-Use edges, and zero-magic structural advisories."""

    role_lifecycles: tuple[RoleLifecycleSummary, ...]
    wakeup_subscriptions: tuple[WakeupSubscriptionFact, ...]
    wakeup_overlaps: tuple[str, ...]
    artifact_dataflows: tuple[ArtifactDataflowEdge, ...]
    advisories: tuple[str, ...]


MODULE_INDEX_CACHE: dict[Path, ParsedModuleRecord] = {}


# ------------------------------------------------------------------
# Public entry points
# ------------------------------------------------------------------


def extract_orchestration_ir(
    units: Sequence[WorkflowIntrospectionUnit],
) -> OrchestrationIrReport:
    """Extract role lifecycles, wakeup matrices, Def-Use edges, and advisories across `units`.

    Called by `verify_loaded_workflow` after instantiating the primary workflow, companion
    sidecars, and any coupled inner workflow inside the temporary sandbox.

    Extraction flow:
        load single-pass cached AST indexes across each unit's package & MRO modules
          --> extract `RoleLifecycleSummary` + Pydantic `CadenceParameterFact` per role
          --> extract `WakeupSubscriptionFact` per controller & compute `wakeup_overlaps`
          --> trace cross-state `ArtifactDataflowEdge` across `.j2`, Python builders, & hooks
          --> synthesize zero-threshold topological `advisories` (0 false-positive violations)
    """
    modules_by_unit: dict[int, tuple[ParsedModuleRecord, ...]] = {
        idx: collect_unit_python_modules(unit.workflow_obj, unit.package_dir)
        for idx, unit in enumerate(units)
    }

    lifecycles: list[RoleLifecycleSummary] = []
    subscriptions: list[WakeupSubscriptionFact] = []
    for idx, unit in enumerate(units):
        unit_modules = modules_by_unit[idx]
        cadence_by_model = extract_unit_cadence_parameters(unit, unit_modules)
        for role_name, agent_instance in unit.role_instances.items():
            role_tools = set(unit.role_schemas.get(role_name, {}))
            summary = build_role_lifecycle_summary(
                unit=unit,
                role_name=role_name,
                agent_instance=agent_instance,
                role_tools=role_tools,
                unit_modules=unit_modules,
                cadence_by_model=cadence_by_model,
            )
            lifecycles.append(summary)
            subscriptions.extend(
                extract_controller_wakeups(
                    controller_id=summary.controller_id,
                    unit=unit,
                    role_name=role_name,
                    agent_instance=agent_instance,
                    role_tools=role_tools,
                    unit_modules=unit_modules,
                )
            )

    deduped_subs = deduplicate_wakeup_subscriptions(subscriptions)
    overlaps = compute_wakeup_overlaps(deduped_subs, lifecycles)
    dataflows = extract_artifact_dataflows(units, modules_by_unit)
    advisories = synthesize_topological_advisories(
        lifecycles=lifecycles,
        subscriptions=deduped_subs,
        overlaps=overlaps,
        dataflows=dataflows,
        units=units,
    )
    return OrchestrationIrReport(
        role_lifecycles=tuple(lifecycles),
        wakeup_subscriptions=deduped_subs,
        wakeup_overlaps=overlaps,
        artifact_dataflows=dataflows,
        advisories=advisories,
    )


def infer_role_continuity_policy(
    *,
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
    role_name: str,
    agent_instance: BaseAgent,
    role_tools: set[str],
) -> tuple[ConversationContinuityKind, tuple[str, ...], tuple[str, ...]]:
    """Infer `(continuity_kind, reset_sites, rotation_sites)` for one role via cached AST index."""
    unit_modules = collect_unit_python_modules(workflow_obj, package_dir)
    uses_resident_coord = bool(
        getattr(type(workflow_obj), "uses_resident_coordinator", False)
        and getattr(workflow_obj, "attached_parent", None) is None
    )
    return classify_role_continuity_from_modules(
        role_name=role_name,
        agent_instance=agent_instance,
        role_tools=role_tools,
        unit_modules=unit_modules,
        uses_resident_coordinator=uses_resident_coord,
    )


# ------------------------------------------------------------------
# Single-pass O(|AST|) module indexing & cache
# ------------------------------------------------------------------


def format_display_path(path: Path) -> str:
    """Format `path` relative to `forersi/workflows/` or `forersi/` for compact `file:line` refs."""
    posix = path.as_posix()
    for anchor in ("/src/forersi/workflows/", "/forersi/workflows/"):
        if anchor in posix:
            return posix.split(anchor, 1)[1]
    for anchor in ("/src/forersi/", "/forersi/"):
        if anchor in posix:
            return posix.split(anchor, 1)[1]
    parts = path.parts
    return "/".join(parts[-3:]) if len(parts) >= 3 else path.name


def describe_counter_rule(counter_function: object) -> str:
    """Quote a wakeup counter's own docstring so IR gate descriptions cannot drift from the code."""
    docstring = inspect.getdoc(counter_function) or ""
    return " ".join(docstring.split())


def load_parsed_module(py_path: Path) -> ParsedModuleRecord | None:
    """Parse and index `py_path` once per `(mtime_ns, size)` across the entire Python process."""
    try:
        resolved = py_path.resolve()
        stat_res = resolved.stat()
    except OSError:
        return None
    cached = MODULE_INDEX_CACHE.get(resolved)
    if (
        cached is not None
        and cached.mtime_ns == stat_res.st_mtime_ns
        and cached.size == stat_res.st_size
    ):
        return cached

    try:
        source_text = resolved.read_text(encoding="utf-8")
        tree = ast.parse(source_text, filename=str(resolved))
    except (OSError, SyntaxError, UnicodeError):
        return None

    display_path = format_display_path(resolved)
    field_lines: dict[tuple[str, str], int] = {}
    functions: list[IndexedFunctionSummary] = []
    method_calls: dict[str, list[str]] = {}
    preemption_sites: list[tuple[str, str]] = []
    downshift_sites: list[str] = []
    markdown_literals: set[str] = set()
    module_constants: dict[str, frozenset[str]] = {}

    def index_function(
        owner_cls: str | None,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        names_lower: set[str] = set()
        attrs_loaded: set[str] = set()
        str_consts: set[str] = set()
        called_methods: set[str] = set()
        called_names: set[str] = set()
        turn_receivers: set[str] = set()
        reset_sites: list[str] = []
        rotation_sites: list[str] = []
        wakeup_events: list[IndexedWakeupCall] = []
        has_uncond_reset = False
        has_turn_while = False
        has_raise = False

        def walk_expr(expr: ast.AST, *, in_while: bool, in_fault_guard: bool) -> None:
            nonlocal has_uncond_reset, has_turn_while
            stack = [expr]
            while stack:
                cur = stack.pop()
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(cur, ast.Name):
                    names_lower.add(cur.id.lower())
                    if cur.id in PREEMPTION_METHODS:
                        preemption_sites.append((cur.id, f"{display_path}:{cur.lineno}"))
                elif isinstance(cur, ast.Attribute):
                    attrs_loaded.add(cur.attr)
                    if cur.attr in (
                        "next_check_at_epoch",
                        "cold_start_checkin_seconds",
                    ) and isinstance(cur.ctx, ast.Load):
                        wakeup_events.append(
                            IndexedWakeupCall(
                                kind=f"timer_attr:{cur.attr}",
                                lineno=cur.lineno,
                                kwargs_repr={},
                            )
                        )
                elif isinstance(cur, ast.Constant) and isinstance(cur.value, str):
                    val = cur.value
                    if len(val) <= 120:
                        str_consts.add(val)
                        if val.endswith(".md"):
                            markdown_literals.add(val)
                        for tracked in TRACKED_SHARED_FILENAMES:
                            if tracked in val:
                                str_consts.add(tracked)
                                markdown_literals.add(tracked)
                elif isinstance(cur, ast.Call):
                    if isinstance(cur.func, ast.Attribute):
                        mname = cur.func.attr
                        called_methods.add(mname)
                        loc = f"{display_path}:{cur.lineno}"
                        method_calls.setdefault(mname, []).append(loc)
                        if (
                            mname in TURN_EXECUTION_METHODS
                            or mname in ROTATION_METHODS
                            or mname == "reset_conversation"
                        ):
                            if in_while and mname in TURN_EXECUTION_METHODS:
                                has_turn_while = True
                            recv = cur.func.value
                            if isinstance(recv, ast.Name) and recv.id not in ("self", "workflow"):
                                turn_receivers.add(recv.id.lower())
                            elif isinstance(recv, ast.Attribute):
                                turn_receivers.add(recv.attr.lower())
                            if (
                                mname == "rotate_lead_if_needed"
                                and cur.args
                                and isinstance(cur.args[0], ast.Name)
                            ):
                                turn_receivers.add(cur.args[0].id.lower())
                        if mname == "reset_conversation":
                            reset_sites.append(loc)
                            if in_while and not in_fault_guard:
                                has_uncond_reset = True
                        elif mname in ROTATION_METHODS:
                            rotation_sites.append(loc)
                        if mname in PREEMPTION_METHODS:
                            preemption_sites.append((mname, loc))
                        if mname in (
                            "wait_for_wakeup",
                            "evaluate_wakeup_signals",
                            "consume_watchdog_wake_reasons",
                        ):
                            kw_repr = {
                                kw.arg: ast.unparse(kw.value) for kw in cur.keywords if kw.arg
                            }
                            wakeup_events.append(
                                IndexedWakeupCall(
                                    kind=f"method:{mname}",
                                    lineno=cur.lineno,
                                    kwargs_repr=kw_repr,
                                )
                            )
                    elif isinstance(cur.func, ast.Name):
                        fname = cur.func.id
                        called_names.add(fname)
                        if fname == "compute_settled_since_primary_advance":
                            wakeup_events.append(
                                IndexedWakeupCall(
                                    kind="stall_streak",
                                    lineno=cur.lineno,
                                    kwargs_repr={},
                                )
                            )
                        elif fname == "count_settled_candidates_behind_external_reference":
                            wakeup_events.append(
                                IndexedWakeupCall(
                                    kind="external_ref_lag_streak",
                                    lineno=cur.lineno,
                                    kwargs_repr={},
                                )
                            )
                        elif fname == "count_trailing_zero_hardware_retirements":
                            wakeup_events.append(
                                IndexedWakeupCall(
                                    kind="zero_hardware_retire_streak",
                                    lineno=cur.lineno,
                                    kwargs_repr={},
                                )
                            )
                        elif fname == "detect_inner_frontier_or_gap_stagnation":
                            wakeup_events.append(
                                IndexedWakeupCall(
                                    kind="outer_frontier_or_gap_stagnation",
                                    lineno=cur.lineno,
                                    kwargs_repr={},
                                )
                            )
                for child in ast.iter_child_nodes(cur):
                    stack.append(child)

        def walk_stmts(
            stmts: Sequence[ast.stmt],
            *,
            in_while: bool,
            in_fault_guard: bool,
        ) -> None:
            nonlocal has_raise
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    index_function(owner_cls, stmt)
                    continue
                if isinstance(stmt, ast.ClassDef):
                    index_class(stmt)
                    continue
                if isinstance(stmt, ast.Raise):
                    has_raise = True
                if isinstance(stmt, ast.Assign):
                    check_single_event_downshift(stmt, display_path, downshift_sites)
                if isinstance(stmt, ast.While):
                    walk_expr(stmt.test, in_while=in_while, in_fault_guard=in_fault_guard)
                    walk_stmts(stmt.body, in_while=True, in_fault_guard=in_fault_guard)
                    walk_stmts(stmt.orelse, in_while=in_while, in_fault_guard=in_fault_guard)
                    continue
                if isinstance(stmt, ast.If):
                    walk_expr(stmt.test, in_while=in_while, in_fault_guard=in_fault_guard)
                    guarded = in_fault_guard or is_conditional_fault_guard(stmt.test)
                    walk_stmts(stmt.body, in_while=in_while, in_fault_guard=guarded)
                    walk_stmts(stmt.orelse, in_while=in_while, in_fault_guard=True)
                    continue
                if isinstance(stmt, ast.Try):
                    walk_stmts(stmt.body, in_while=in_while, in_fault_guard=in_fault_guard)
                    for handler in stmt.handlers:
                        walk_stmts(handler.body, in_while=in_while, in_fault_guard=True)
                    walk_stmts(stmt.orelse, in_while=in_while, in_fault_guard=in_fault_guard)
                    walk_stmts(stmt.finalbody, in_while=in_while, in_fault_guard=in_fault_guard)
                    continue
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    walk_expr(stmt.target, in_while=in_while, in_fault_guard=in_fault_guard)
                    walk_expr(stmt.iter, in_while=in_while, in_fault_guard=in_fault_guard)
                    walk_stmts(stmt.body, in_while=in_while, in_fault_guard=in_fault_guard)
                    walk_stmts(stmt.orelse, in_while=in_while, in_fault_guard=in_fault_guard)
                    continue
                if isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        walk_expr(
                            item.context_expr,
                            in_while=in_while,
                            in_fault_guard=in_fault_guard,
                        )
                    walk_stmts(stmt.body, in_while=in_while, in_fault_guard=in_fault_guard)
                    continue
                for child in ast.iter_child_nodes(stmt):
                    walk_expr(child, in_while=in_while, in_fault_guard=in_fault_guard)

        walk_stmts(fn_node.body, in_while=False, in_fault_guard=False)
        if (
            "watchdog_causal_reset_filename" in names_lower
            and "is_file" in called_methods
            and "write_private_text" not in called_names
        ):
            wakeup_events.append(
                IndexedWakeupCall(
                    kind="causal_reset_marker",
                    lineno=fn_node.lineno,
                    kwargs_repr={},
                )
            )

        all_args = (*fn_node.args.args, *fn_node.args.kwonlyargs)
        param_text = " ".join(
            f"{arg.arg} {ast.unparse(arg.annotation) if arg.annotation else ''}" for arg in all_args
        ).lower()
        arg_names = tuple(arg.arg.lower() for arg in all_args)

        functions.append(
            IndexedFunctionSummary(
                display_path=display_path,
                class_name=owner_cls,
                func_name=fn_node.name,
                lineno=fn_node.lineno,
                param_text_lower=param_text,
                arg_names_lower=arg_names,
                names_lower=frozenset(names_lower),
                attributes_loaded=frozenset(attrs_loaded),
                string_constants=frozenset(str_consts),
                called_methods=frozenset(called_methods),
                called_names=frozenset(called_names),
                turn_receivers_lower=frozenset(turn_receivers),
                reset_sites=tuple(dict.fromkeys(reset_sites)),
                rotation_sites=tuple(dict.fromkeys(rotation_sites)),
                has_unconditional_loop_reset=has_uncond_reset,
                has_turn_while_loop=has_turn_while,
                is_noop_validator=(
                    fn_node.name.startswith("validate_") and is_noop_validation_method(fn_node)
                ),
                has_raise=has_raise,
                wakeup_events=tuple(wakeup_events),
            )
        )

    def index_class(cls_node: ast.ClassDef) -> None:
        for stmt in cls_node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                field_lines[(cls_node.name, stmt.target.id)] = stmt.lineno
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        field_lines[(cls_node.name, target.id)] = stmt.lineno
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                index_function(cls_node.name, stmt)
            elif isinstance(stmt, ast.ClassDef):
                index_class(stmt)

    for top_stmt in tree.body:
        if isinstance(top_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            index_function(None, top_stmt)
        elif isinstance(top_stmt, ast.ClassDef):
            index_class(top_stmt)
        elif isinstance(top_stmt, (ast.Assign, ast.AnnAssign)):
            rhs = top_stmt.value
            if rhs is None:
                continue
            const_strings: set[str] = set()
            for sub in ast.walk(rhs):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    val = sub.value
                    if len(val) <= 240:
                        const_strings.add(val)
                        if val.endswith(".md"):
                            markdown_literals.add(val)
                        for tracked in TRACKED_SHARED_FILENAMES:
                            if tracked in val:
                                const_strings.add(tracked)
                                markdown_literals.add(tracked)
            if const_strings:
                frozen_consts = frozenset(const_strings)
                targets = (
                    top_stmt.targets if isinstance(top_stmt, ast.Assign) else [top_stmt.target]
                )
                for target in targets:
                    if isinstance(target, ast.Name):
                        module_constants[target.id.lower()] = frozen_consts

    by_name: dict[str, list[IndexedFunctionSummary]] = {}
    for fn_sum in functions:
        by_name.setdefault(fn_sum.func_name, []).append(fn_sum)

    record = ParsedModuleRecord(
        path=resolved,
        display_path=display_path,
        mtime_ns=stat_res.st_mtime_ns,
        size=stat_res.st_size,
        functions=tuple(functions),
        functions_by_name={k: tuple(v) for k, v in by_name.items()},
        class_field_lines=field_lines,
        method_call_sites={k: tuple(dict.fromkeys(v)) for k, v in method_calls.items()},
        preemption_sites=tuple(dict.fromkeys(preemption_sites)),
        single_event_downshift_sites=tuple(dict.fromkeys(downshift_sites)),
        markdown_literals=frozenset(markdown_literals),
        module_constants=module_constants,
    )
    MODULE_INDEX_CACHE[resolved] = record
    return record


def collect_intra_module_callee_closure(
    module: ParsedModuleRecord | None,
    root_func_names: Sequence[str],
) -> FunctionCallChainTokens:
    """Traverse intra-module callees from `root_func_names` and expand referenced module constants."""
    if module is None:
        return FunctionCallChainTokens(
            root_location="",
            visited_functions=(),
            tokens=frozenset(),
            attributes_lower=frozenset(),
            names_lower=frozenset(),
            string_constants=frozenset(),
        )

    queue: list[IndexedFunctionSummary] = []
    seen: set[tuple[str, int]] = set()
    for root_name in root_func_names:
        for root_fn in module.functions_by_name.get(root_name, ()):
            key = (root_fn.display_path, root_fn.lineno)
            if key not in seen:
                seen.add(key)
                queue.append(root_fn)

    if not queue:
        return FunctionCallChainTokens(
            root_location=module.display_path,
            visited_functions=(),
            tokens=frozenset(),
            attributes_lower=frozenset(),
            names_lower=frozenset(),
            string_constants=frozenset(),
        )

    visited: list[IndexedFunctionSummary] = []
    all_tokens: set[str] = set()
    attrs_lower: set[str] = set()
    names_lower: set[str] = set()
    str_consts: set[str] = set()

    idx = 0
    while idx < len(queue):
        fn = queue[idx]
        idx += 1
        visited.append(fn)
        fn_attrs_lower = {attr.lower() for attr in fn.attributes_loaded}
        attrs_lower.update(fn_attrs_lower)
        names_lower.update(fn.names_lower)
        names_lower.update(n.lower() for n in fn.called_names)
        names_lower.update(m.lower() for m in fn.called_methods)
        str_consts.update(fn.string_constants)

        all_tokens.update(fn.string_constants)
        all_tokens.update(fn.attributes_loaded)
        all_tokens.update(fn_attrs_lower)
        all_tokens.update(fn.names_lower)
        all_tokens.update(fn.called_names)
        all_tokens.update(fn.called_methods)
        all_tokens.update(n.lower() for n in fn.called_names)
        all_tokens.update(m.lower() for m in fn.called_methods)

        for ident in fn.names_lower | fn_attrs_lower:
            if ident in module.module_constants:
                const_vals = module.module_constants[ident]
                str_consts.update(const_vals)
                all_tokens.update(const_vals)
                all_tokens.update(val.lower() for val in const_vals)

        for callee_name in (*fn.called_names, *fn.called_methods):
            for callee_fn in module.functions_by_name.get(callee_name, ()):
                callee_key = (callee_fn.display_path, callee_fn.lineno)
                if callee_key not in seen:
                    seen.add(callee_key)
                    queue.append(callee_fn)

    root_loc = f"{visited[0].display_path}:{visited[0].lineno}"
    return FunctionCallChainTokens(
        root_location=root_loc,
        visited_functions=tuple(visited),
        tokens=frozenset(all_tokens),
        attributes_lower=frozenset(attrs_lower),
        names_lower=frozenset(names_lower),
        string_constants=frozenset(str_consts),
    )


def check_single_event_downshift(
    assign_stmt: ast.Assign,
    display_path: str,
    downshift_sites: list[str],
) -> None:
    """Record `<display_path>:<lineno>` if `assign_stmt` sets or clamps `wake_after_inner_events` to `1`."""
    matches_target = any(
        (isinstance(t, ast.Attribute) and t.attr == "wake_after_inner_events")
        or (isinstance(t, ast.Name) and t.id == "wake_after_inner_events")
        for t in assign_stmt.targets
    )
    if not matches_target:
        return
    rhs = assign_stmt.value
    if (isinstance(rhs, ast.Constant) and rhs.value == 1) or (
        isinstance(rhs, ast.Call)
        and isinstance(rhs.func, ast.Name)
        and rhs.func.id == "min"
        and any(isinstance(a, ast.Constant) and a.value == 1 for a in rhs.args)
    ):
        downshift_sites.append(f"{display_path}:{assign_stmt.lineno}")


def collect_unit_python_modules(
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
) -> tuple[ParsedModuleRecord, ...]:
    """Collect cached `ParsedModuleRecord`s for `workflow_obj` and its `forersi.workflows.*` bases."""
    candidate_dirs: list[Path] = []
    if package_dir is not None and package_dir.is_dir():
        candidate_dirs.append(package_dir.resolve())

    for base_cls in inspect.getmro(type(workflow_obj)):
        if base_cls in (object, BaseWorkflow):
            continue
        mod_name = getattr(base_cls, "__module__", "")
        if not mod_name.startswith("forersi.workflows."):
            continue
        with suppress(OSError, TypeError):
            src = inspect.getsourcefile(base_cls)
            if src:
                parent_dir = Path(src).resolve().parent
                if parent_dir not in candidate_dirs:
                    candidate_dirs.append(parent_dir)

    if getattr(type(workflow_obj), "uses_resident_coordinator", False):
        with suppress(Exception):
            coord_spec = importlib.util.find_spec("forersi.workflow_runtimes.coordinator_loop")
            if coord_spec is not None and coord_spec.origin:
                coord_file = Path(coord_spec.origin).resolve()
                if coord_file.is_file() and coord_file.parent not in candidate_dirs:
                    seen_paths_init = {coord_file}
                else:
                    seen_paths_init = set()
            else:
                seen_paths_init = set()
    else:
        seen_paths_init = set()

    seen_paths: set[Path] = set()
    records: list[ParsedModuleRecord] = []
    for extra_file in sorted(seen_paths_init):
        seen_paths.add(extra_file)
        if (parsed := load_parsed_module(extra_file)) is not None:
            records.append(parsed)
    for directory in candidate_dirs:
        for py_file in sorted(directory.glob("*.py")):
            resolved = py_file.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            if (parsed := load_parsed_module(resolved)) is not None:
                records.append(parsed)
    return tuple(records)


# ------------------------------------------------------------------
# Role lifecycle continuity & Pydantic cadence extraction
# ------------------------------------------------------------------


def function_matches_role(
    fn: IndexedFunctionSummary,
    *,
    role_name: str,
    agent_mro_names: set[str],
    role_aliases: set[str],
    role_tools: set[str],
    peer_aliases: set[str],
) -> bool:
    """Return `True` when pre-indexed `fn` drives turns or conversation lifecycle for `role_name`."""
    _ = role_name
    if fn.class_name in agent_mro_names:
        return True
    has_turn_call = bool(fn.called_methods & TURN_EXECUTION_METHODS)
    if role_tools and (fn.string_constants & role_tools) and has_turn_call:
        return True

    if (
        fn.turn_receivers_lower
        and any(peer in fn.turn_receivers_lower for peer in peer_aliases)
        and not any(alias in fn.turn_receivers_lower for alias in role_aliases)
    ):
        return False

    fn_lower = fn.func_name.lower()
    mentions_in_sig_or_recv = any(
        alias
        and (alias in fn_lower or alias in fn.param_text_lower or alias in fn.turn_receivers_lower)
        for alias in role_aliases
    )
    if not mentions_in_sig_or_recv:
        return bool(
            fn.class_name
            and any(alias and alias in fn.class_name.lower() for alias in role_aliases)
        )
    mentions_peer_in_sig = any(
        peer and (peer in fn_lower or peer in fn.param_text_lower) for peer in peer_aliases
    )
    if mentions_peer_in_sig and not any(
        alias and (alias in fn_lower or alias in fn.param_text_lower) for alias in role_aliases
    ):
        return False
    return has_turn_call or bool(fn.called_methods & (ROTATION_METHODS | {"reset_conversation"}))


def collect_role_functions(
    *,
    role_name: str,
    agent_cls: type[BaseAgent],
    role_tools: set[str],
    peer_role_names: set[str],
    unit_modules: Sequence[ParsedModuleRecord],
) -> list[IndexedFunctionSummary]:
    """Collect primary driver functions and 1-hop intra-unit helpers for `role_name` in O(1)."""
    agent_mro_names = {
        cls.__name__ for cls in inspect.getmro(agent_cls) if cls not in (object, BaseAgent)
    }
    role_lower = role_name.lower()
    cls_stem = agent_cls.__name__.removesuffix("Agent").lower()
    role_aliases = {role_lower, cls_stem}
    peer_aliases = {p.lower() for p in peer_role_names if p.lower() not in role_aliases}

    all_fns = [fn for mod in unit_modules for fn in mod.functions]
    direct = [
        fn
        for fn in all_fns
        if function_matches_role(
            fn,
            role_name=role_name,
            agent_mro_names=agent_mro_names,
            role_aliases=role_aliases,
            role_tools=role_tools,
            peer_aliases=peer_aliases,
        )
    ]
    helper_names: set[str] = set()
    for fn in direct:
        helper_names.update(fn.called_names)
        helper_names.update(fn.called_methods)

    expanded = list(direct)
    seen = {(fn.display_path, fn.lineno) for fn in direct}
    for mod in unit_modules:
        for helper_name in helper_names:
            for candidate in mod.functions_by_name.get(helper_name, ()):
                key = (candidate.display_path, candidate.lineno)
                if key in seen:
                    continue
                cand_sig = f"{candidate.func_name.lower()} {' '.join(candidate.arg_names_lower)}"
                if any(peer in cand_sig for peer in peer_aliases) and not any(
                    alias in cand_sig for alias in role_aliases
                ):
                    continue
                seen.add(key)
                expanded.append(candidate)
    return expanded


def is_conditional_fault_guard(test_expr: ast.expr) -> bool:
    """Return `True` when an `if <test_expr>:` guard discriminates faults, rejections, or actions."""
    unparsed = ast.unparse(test_expr).lower()
    if any(token in unparsed for token in FAULT_GUARD_TOKENS):
        return True
    return "action" in unparsed and ("==" in unparsed or "!=" in unparsed or " in " in unparsed)


def classify_role_continuity_from_modules(
    *,
    role_name: str,
    agent_instance: BaseAgent,
    role_tools: set[str],
    unit_modules: Sequence[ParsedModuleRecord],
    peer_role_names: set[str] | None = None,
    uses_resident_coordinator: bool = False,
) -> tuple[ConversationContinuityKind, tuple[str, ...], tuple[str, ...]]:
    """Classify a role's conversation continuity policy purely from cached AST summaries."""
    is_entry_coordinator = (
        agent_instance.agent_runtime.operator_chat_owned or role_name == "Coordinator"
    )
    if is_entry_coordinator and not uses_resident_coordinator:
        base_wf_mod = load_parsed_module(Path(inspect.getfile(BaseWorkflow)).resolve())
        rot_sites: tuple[str, ...] = ()
        if base_wf_mod is not None:
            for fn in base_wf_mod.functions_by_name.get("poll_operator_chat_lifecycle", ()):
                rot_sites = (f"{base_wf_mod.display_path}:{fn.lineno}",)
        return ("continuous_watermark_rotated", (), rot_sites)

    matched_fns = collect_role_functions(
        role_name=role_name,
        agent_cls=type(agent_instance),
        role_tools=role_tools,
        peer_role_names=peer_role_names or set(),
        unit_modules=unit_modules,
    )
    reset_sites: list[str] = []
    rotation_sites: list[str] = []
    has_unconditional_loop_reset = False
    has_any_while_loop = False

    for fn in matched_fns:
        reset_sites.extend(fn.reset_sites)
        rotation_sites.extend(fn.rotation_sites)
        has_unconditional_loop_reset = (
            has_unconditional_loop_reset or fn.has_unconditional_loop_reset
        )
        has_any_while_loop = has_any_while_loop or fn.has_turn_while_loop

    if is_entry_coordinator and not rotation_sites:
        base_wf_mod = load_parsed_module(Path(inspect.getfile(BaseWorkflow)).resolve())
        if base_wf_mod is not None:
            for fn in base_wf_mod.functions_by_name.get("poll_operator_chat_lifecycle", ()):
                rotation_sites.append(f"{base_wf_mod.display_path}:{fn.lineno}")

    dedup_resets = tuple(dict.fromkeys(reset_sites))
    dedup_rotations = tuple(dict.fromkeys(rotation_sites))

    if has_unconditional_loop_reset:
        kind: ConversationContinuityKind = "unconditional_per_turn_reset"
    elif dedup_resets and not has_any_while_loop and not dedup_rotations:
        kind = "per_invocation_blind_reset"
    elif dedup_rotations or is_entry_coordinator:
        kind = "continuous_watermark_rotated"
    elif dedup_resets:
        kind = "conditional_fault_reset"
    else:
        kind = "single_shot_or_unspecified"
    return kind, dedup_resets, dedup_rotations


def extract_unit_cadence_parameters(
    unit: WorkflowIntrospectionUnit,
    unit_modules: Sequence[ParsedModuleRecord],
) -> dict[str, list[CadenceParameterFact]]:
    """Reflect Pydantic models in `unit` for timer, event-step, and watermark fields."""
    discovered_models: dict[str, tuple[type[BaseModel], ParsedModuleRecord | None]] = {}

    ckpt_cls = getattr(unit.workflow_obj, "checkpoint_cls", None)
    if isinstance(ckpt_cls, type) and issubclass(ckpt_cls, BaseModel):
        discovered_models[ckpt_cls.__name__] = (ckpt_cls, find_model_module(ckpt_cls, unit_modules))
    ckpt_inst = getattr(unit.workflow_obj, "checkpoint", None)
    if isinstance(ckpt_inst, BaseModel):
        cls_obj = type(ckpt_inst)
        discovered_models.setdefault(
            cls_obj.__name__, (cls_obj, find_model_module(cls_obj, unit_modules))
        )

    unit_pkgs = {
        pkg
        for obj in (unit.workflow_obj, *unit.role_instances.values())
        if (mod := inspect.getmodule(type(obj))) is not None
        and (pkg := getattr(mod, "__package__", None))
    }
    for mod_name, mod_obj in list(sys.modules.items()):
        if mod_obj is None or not any(
            mod_name == pkg or mod_name.startswith(f"{pkg}.") for pkg in unit_pkgs
        ):
            continue
        for _, member in inspect.getmembers(mod_obj):
            if (
                isinstance(member, type)
                and issubclass(member, BaseModel)
                and member is not BaseModel
            ):
                discovered_models.setdefault(
                    member.__name__, (member, find_model_module(member, unit_modules))
                )

    facts_by_model: dict[str, list[CadenceParameterFact]] = {}
    for model_name, (model_cls, parsed_mod) in sorted(discovered_models.items()):
        for field_name, field_info in model_cls.model_fields.items():
            if not any(tok in field_name for tok in CADENCE_FIELD_TOKENS):
                continue
            if field_info.default is not PydanticUndefined:
                default_repr = repr(field_info.default)
            elif field_info.default_factory is not None:
                default_repr = f"{getattr(field_info.default_factory, '__name__', 'factory')}()"
            else:
                default_repr = "required"
            constraints = format_field_constraints(field_info.metadata)
            lineno = (
                parsed_mod.class_field_lines.get((model_name, field_name), 1)
                if parsed_mod is not None
                else 1
            )
            loc = f"{parsed_mod.display_path}:{lineno}" if parsed_mod is not None else model_name
            facts_by_model.setdefault(model_name, []).append(
                CadenceParameterFact(
                    owner_model=model_name,
                    field_name=field_name,
                    default_repr=default_repr,
                    constraints_repr=constraints,
                    description=(field_info.description or "").strip(),
                    source_location=loc,
                )
            )
    return facts_by_model


def find_model_module(
    model_cls: type[BaseModel],
    unit_modules: Sequence[ParsedModuleRecord],
) -> ParsedModuleRecord | None:
    """Resolve the `ParsedModuleRecord` declaring `model_cls`."""
    with suppress(OSError, TypeError):
        src = inspect.getsourcefile(model_cls)
        if src:
            resolved = Path(src).resolve()
            for mod in unit_modules:
                if mod.path == resolved:
                    return mod
            return load_parsed_module(resolved)
    return None


def format_field_constraints(metadata: Sequence[Any]) -> str:
    """Format `annotated_types` numeric bounds (`ge`, `gt`, `le`, `lt`) without magic assumptions."""
    parts: list[str] = []
    for meta_item in metadata:
        for attr in ("ge", "gt", "le", "lt", "min_length", "max_length"):
            val = getattr(meta_item, attr, None)
            if val is not None:
                parts.append(f"{attr}={val!r}")
    return ", ".join(parts)


def infer_concurrency_driver(
    workflow_obj: BaseWorkflow,
    role_name: str,
    agent_instance: BaseAgent,
) -> str:
    """Identify the slot scaling or concurrency driver governing `role_name`."""
    if agent_instance.agent_runtime.operator_chat_owned or role_name == "Coordinator":
        if getattr(type(workflow_obj), "uses_resident_coordinator", False) and (
            getattr(workflow_obj, "attached_parent", None) is None
        ):
            return "resident_entry_coordinator_loop(RESIDENT_WATCH)"
        return "single_entry_operator_pane"
    if role_name == "Explorer" and hasattr(workflow_obj, "explorers"):
        return "elastic_slot_pool(1..authorized_explorer_slots)"
    if role_name == "Experimenter" and hasattr(workflow_obj, "experiments"):
        return "unit_leased_worker_pool(ExperimentLeaseTable)"
    if role_name == "Checker":
        return "cross_family_blind_reviewer_pool"
    if getattr(workflow_obj, "lead_role_cls", None) is type(agent_instance):
        return (
            f"single_lead_loop({getattr(workflow_obj, 'lead_workgroup_name', role_name.lower())})"
        )
    return "workgroup_member_loop"


def build_role_lifecycle_summary(
    *,
    unit: WorkflowIntrospectionUnit,
    role_name: str,
    agent_instance: BaseAgent,
    role_tools: set[str],
    unit_modules: Sequence[ParsedModuleRecord],
    cadence_by_model: Mapping[str, Sequence[CadenceParameterFact]],
) -> RoleLifecycleSummary:
    """Build a complete `RoleLifecycleSummary` for `(unit, role_name)`."""
    peer_roles = set(unit.role_instances) - {role_name}
    uses_resident_coord = bool(
        getattr(type(unit.workflow_obj), "uses_resident_coordinator", False)
        and getattr(unit.workflow_obj, "attached_parent", None) is None
    )
    continuity_kind, reset_sites, rotation_sites = classify_role_continuity_from_modules(
        role_name=role_name,
        agent_instance=agent_instance,
        role_tools=role_tools,
        unit_modules=unit_modules,
        peer_role_names=peer_roles,
        uses_resident_coordinator=uses_resident_coord,
    )

    preemption_found: list[str] = []
    if "replace_inner_watchdog" in role_tools:
        preemption_found.append("replace_inner_watchdog(tool)")
    receives_watchdog_preemption = role_name in unit.workflow_obj.watchdog_preemptable_role_names
    for mod in unit_modules:
        for method_name, loc in mod.preemption_sites:
            is_operator_notice = (
                method_name == "deliver_agent_notice" and role_name == "Coordinator"
            )
            is_watchdog_preemption = receives_watchdog_preemption and method_name in (
                "kick_and_respawn",
                "preempt_and_steer",
            )
            if is_operator_notice or is_watchdog_preemption:
                preemption_found.append(f"{method_name}@{loc}")

    role_lower = role_name.lower()
    cadence_params: list[CadenceParameterFact] = []
    if role_name == "Coordinator":
        if uses_resident_coord:
            for model_name, facts in cadence_by_model.items():
                if "coordinator" in model_name.lower():
                    cadence_params.extend(facts)
    elif role_name != "Checker":
        for model_name, facts in cadence_by_model.items():
            model_lower = model_name.lower()
            if (
                role_lower in model_lower
                or "checkpoint" in model_lower
                or "hypothesis" in model_lower
                or ("supervision" in model_lower and role_lower == "supervisor")
                or ("watchdog" in model_lower and role_lower == "watchdog")
            ):
                cadence_params.extend(facts)

    return RoleLifecycleSummary(
        layer_label=unit.layer_label,
        workflow_name=unit.workflow_name,
        role_name=role_name,
        continuity_kind=continuity_kind,
        reset_call_sites=reset_sites,
        rotation_call_sites=rotation_sites,
        preemption_primitives=tuple(dict.fromkeys(preemption_found[:8])),
        concurrency_driver=infer_concurrency_driver(unit.workflow_obj, role_name, agent_instance),
        cadence_parameters=tuple(cadence_params),
    )


# ------------------------------------------------------------------
# Multi-controller wakeup subscription & cross-layer overlap extraction
# ------------------------------------------------------------------


def extract_controller_wakeups(
    *,
    controller_id: str,
    unit: WorkflowIntrospectionUnit,
    role_name: str,
    agent_instance: BaseAgent,
    role_tools: set[str],
    unit_modules: Sequence[ParsedModuleRecord],
) -> list[WakeupSubscriptionFact]:
    """Extract deterministic wakeup triggers subscribed by `unit::role_name`'s Python driver loop."""
    peer_roles = set(unit.role_instances) - {role_name}
    role_fns = collect_role_functions(
        role_name=role_name,
        agent_cls=type(agent_instance),
        role_tools=role_tools,
        peer_role_names=peer_roles,
        unit_modules=unit_modules,
    )
    facts: list[WakeupSubscriptionFact] = []

    wait_sig = inspect.signature(session_monitor.SessionMonitor.wait_for_wakeup)
    default_wake_pulses = bool(wait_sig.parameters["wake_on_inflight_pulses"].default)
    default_wake_watchdog = bool(wait_sig.parameters["wake_on_watchdog_reports"].default)
    default_include_stage = bool(wait_sig.parameters["include_stage_delta"].default)
    session_mon_mod = load_parsed_module(Path(inspect.getfile(session_monitor)).resolve())
    pulse_mon_mod = load_parsed_module(Path(inspect.getfile(inflight_pulse)).resolve())
    default_criteria = inflight_pulse.InFlightWakeCriteria()
    criteria_tag = (
        f"InFlightWakeCriteria(min_error_streak={default_criteria.min_error_streak}, "
        f"min_unprobed_writes={default_criteria.min_unprobed_writes}, "
        f"min_unprobed_added_lines={default_criteria.min_unprobed_added_lines}, "
        f"step_churn_tool_calls={default_criteria.step_churn_tool_calls}, "
        f"min_workspace_growth_added_lines={default_criteria.min_workspace_growth_added_lines}, "
        f"min_workspace_untracked_files={default_criteria.min_workspace_untracked_files})"
    )

    single_event_overrides = list(
        dict.fromkeys(site for mod in unit_modules for site in mod.single_event_downshift_sites)
    )
    has_macro_progress_filter = any(
        "filter_macro_outer_wake_reasons" in fn.names_lower
        or "filter_macro_outer_wake_reasons" in fn.called_names
        or "has_settled_node_on_active_overlay" in fn.names_lower
        for fn in role_fns
    )
    eval_reasons_loc = resolve_function_location(session_mon_mod, "evaluate_wakeup_reasons")
    pulse_fn_loc = resolve_function_location(pulse_mon_mod, "evaluate_wakeup_signals")

    for fn in role_fns:
        for ev in fn.wakeup_events:
            call_loc = f"{fn.display_path}:{ev.lineno}"
            if ev.kind == "method:wait_for_wakeup":
                timeout_expr = ev.kwargs_repr.get("timeout_seconds", "timeout_seconds")
                events_expr = ev.kwargs_repr.get("wake_after_events", "1")
                pulses_expr = ev.kwargs_repr.get(
                    "wake_on_inflight_pulses", repr(default_wake_pulses)
                )
                wd_expr = ev.kwargs_repr.get(
                    "wake_on_watchdog_reports", repr(default_wake_watchdog)
                )
                stage_expr = ev.kwargs_repr.get("include_stage_delta", repr(default_include_stage))

                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="periodic_timer",
                        signal_detail="SessionMonitor.wait_for_wakeup(scheduled_check_window)",
                        effective_gate_expr=f"timeout_seconds={timeout_expr}",
                        source_location=call_loc,
                    )
                )
                if pulses_expr != "False":
                    facts.append(
                        WakeupSubscriptionFact(
                            controller_id=controller_id,
                            signal_family="inflight_pulse",
                            signal_detail=f"InFlightPulseMonitor.evaluate_wakeup_signals ({pulse_fn_loc})",
                            effective_gate_expr=f"wake_on_inflight_pulses={pulses_expr}; {criteria_tag}",
                            source_location=call_loc,
                        )
                    )
                if single_event_overrides and not has_macro_progress_filter:
                    override_note = f" [clamped to 1 at {', '.join(single_event_overrides)}]"
                elif has_macro_progress_filter:
                    override_note = " [macro-filtered via filter_macro_outer_wake_reasons]"
                else:
                    override_note = ""
                progress_detail = (
                    f"hardware_settled_delta + failed_delta >= event_target "
                    f"(include_stage_delta=False; {eval_reasons_loc}; zero-hardware rule: "
                    f"{describe_counter_rule(lineage_queries.is_zero_hardware_local_retirement)})"
                    if stage_expr == "False"
                    else (
                        "hardware_settled_delta + failed_delta + stage_delta >= event_target "
                        f"({eval_reasons_loc})"
                    )
                )
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="pool_progress_delta",
                        signal_detail=progress_detail,
                        effective_gate_expr=f"wake_after_events={events_expr}{override_note}",
                        source_location=call_loc,
                    )
                )
                if wd_expr != "False":
                    facts.append(
                        WakeupSubscriptionFact(
                            controller_id=controller_id,
                            signal_family="peer_controller_event",
                            signal_detail=(
                                "inner_watchdog_intervention_published + "
                                "inner_kick_respawn_published"
                            ),
                            effective_gate_expr=f"wake_on_watchdog_reports={wd_expr}",
                            source_location=call_loc,
                        )
                    )
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="lifecycle_or_stop",
                        signal_detail=(
                            "overlay_rolled_back/rejected, inner_session_stopped, "
                            "inner_experiment_team_blocked, baseline_settled"
                        ),
                        effective_gate_expr="immediate_on_transition",
                        source_location=call_loc,
                    )
                )

            elif ev.kind == "method:evaluate_wakeup_signals":
                pulse_gate = (
                    f"{criteria_tag} [outer session only; inner pulses suppressed when inner_has_own_watchdog]"
                    if unit.layer_label == "companion"
                    and "inner_has_own_watchdog" in fn.names_lower
                    else criteria_tag
                )
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="inflight_pulse",
                        signal_detail=f"InFlightPulseMonitor.evaluate_wakeup_signals ({pulse_fn_loc})",
                        effective_gate_expr=pulse_gate,
                        source_location=call_loc,
                    )
                )
            elif ev.kind == "method:consume_watchdog_wake_reasons":
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="peer_controller_event",
                        signal_detail="parent.consume_watchdog_wake_reasons (Checker directional rejection / accountability)",
                        effective_gate_expr="immediate_on_parent_event",
                        source_location=call_loc,
                    )
                )
            elif ev.kind == "stall_streak":
                counter_rule = describe_counter_rule(
                    lineage_queries.compute_settled_since_primary_advance
                )
                stall_gate = (
                    "streak >= FRONTIER_STALL_THRESHOLD (outer session); inner session stepped at "
                    "2 * FRONTIER_STALL_THRESHOLD when inner_has_own_watchdog"
                    if unit.layer_label == "companion" and "inner_stall_step" in fn.names_lower
                    else "streak >= FRONTIER_STALL_THRESHOLD"
                )
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="frontier_stall_streak",
                        signal_detail=(
                            "max(trailing_non_mature_streak, compute_settled_since_primary_advance); "
                            f"counter rule: {counter_rule}"
                        ),
                        effective_gate_expr=stall_gate,
                        source_location=call_loc,
                    )
                )
            elif ev.kind == "external_ref_lag_streak":
                ref_lag_gate = (
                    "settled_behind_reference >= 2 * FRONTIER_STALL_THRESHOLD when inner_has_own_watchdog "
                    "(else FRONTIER_STALL_THRESHOLD)"
                    if unit.layer_label == "companion" and "inner_stall_step" in fn.names_lower
                    else "settled_behind_reference >= FRONTIER_STALL_THRESHOLD"
                )
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="frontier_stall_streak",
                        signal_detail="count_settled_candidates_behind_external_reference",
                        effective_gate_expr=ref_lag_gate,
                        source_location=call_loc,
                    )
                )
            elif ev.kind == "zero_hardware_retire_streak":
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="frontier_stall_streak",
                        signal_detail=(
                            "count_trailing_zero_hardware_retirements: "
                            f"{describe_counter_rule(lineage_queries.count_trailing_zero_hardware_retirements)}"
                        ),
                        effective_gate_expr="streak >= max(2, active_explorer_slots)",
                        source_location=call_loc,
                    )
                )
            elif ev.kind == "outer_frontier_or_gap_stagnation":
                outer_stag_gate = (
                    "current_settled >= last_stagnation_settled_count + max(3, wave_target)"
                    if "stagnation_wave_step" in fn.names_lower
                    else "current_settled > last_stagnation_settled_count"
                )
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="frontier_stall_streak",
                        signal_detail=(
                            "detect_inner_frontier_or_gap_stagnation: "
                            f"{describe_counter_rule(lineage_queries.compute_settled_since_primary_advance)} "
                            "Also fires on unilateral self-retire streaks: "
                            f"{describe_counter_rule(lineage_queries.count_trailing_local_self_retirements)}"
                        ),
                        effective_gate_expr=outer_stag_gate,
                        source_location=call_loc,
                    )
                )
            elif ev.kind.startswith("timer_attr:"):
                attr_name = ev.kind.split(":", 1)[1]
                timer_gate = (
                    f"checkpoint.{attr_name} [scaled to 2x inner check-in horizon when "
                    "inner_has_own_watchdog alongside outer Supervisor/Checker settlements, "
                    "2 * FRONTIER_STALL_THRESHOLD inner escalations, or inner Watchdog abnormal stop]"
                    if unit.layer_label == "companion"
                    and "inner_has_own_watchdog" in fn.names_lower
                    else f"checkpoint.{attr_name}"
                )
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="periodic_timer",
                        signal_detail=f"adaptive_horizon({attr_name})",
                        effective_gate_expr=timer_gate,
                        source_location=call_loc,
                    )
                )
            elif ev.kind == "causal_reset_marker":
                facts.append(
                    WakeupSubscriptionFact(
                        controller_id=controller_id,
                        signal_family="peer_controller_event",
                        signal_detail="outer_rsi_causal_watchdog_reset (.watchdog-causal-reset)",
                        effective_gate_expr="reset_marker.is_file()",
                        source_location=call_loc,
                    )
                )
    return facts


def resolve_function_location(module: ParsedModuleRecord | None, func_name: str) -> str:
    """Return `<display_path>:<lineno>` for `func_name` inside `module`."""
    if module is None:
        return func_name
    matches = module.functions_by_name.get(func_name, ())
    if matches:
        return f"{module.display_path}:{matches[0].lineno}"
    return module.display_path


def deduplicate_wakeup_subscriptions(
    subscriptions: Sequence[WakeupSubscriptionFact],
) -> tuple[WakeupSubscriptionFact, ...]:
    """Deduplicate `WakeupSubscriptionFact` entries while preserving discovery order."""
    seen: set[tuple[str, str, str]] = set()
    out: list[WakeupSubscriptionFact] = []
    for item in subscriptions:
        key = (item.controller_id, item.signal_family, item.signal_detail)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return tuple(out)


def compute_wakeup_overlaps(
    subscriptions: Sequence[WakeupSubscriptionFact],
    lifecycles: Sequence[RoleLifecycleSummary],
) -> tuple[str, ...]:
    """Detect cross-controller pulse overlaps, cascading wakeups, and slow-loop 1-event clamping."""
    overlaps: list[str] = []
    layer_by_controller = {lc.controller_id: lc.layer_label for lc in lifecycles}

    pulse_subs = [
        sub
        for sub in subscriptions
        if sub.signal_family == "inflight_pulse"
        and "InFlightPulseMonitor.evaluate_wakeup_signals" in sub.signal_detail
        and "inner pulses suppressed when inner_has_own_watchdog" not in sub.effective_gate_expr
    ]
    distinct_pulse_controllers = list(dict.fromkeys(sub.controller_id for sub in pulse_subs))
    if len(distinct_pulse_controllers) >= 2:
        criteria_set = {
            sub.effective_gate_expr.split("InFlightWakeCriteria", 1)[-1]
            for sub in pulse_subs
            if "InFlightWakeCriteria" in sub.effective_gate_expr
        }
        cited = ", ".join(f"`{sub.controller_id}` ({sub.source_location})" for sub in pulse_subs)
        if len(criteria_set) <= 1:
            overlaps.append(
                f"Same-threshold InFlightPulseMonitor double subscription without bandwidth separation: "
                f"{cited} share identical `InFlightWakeCriteria`, so a single worker compaction, error "
                f"streak, or unprobed edit wakes multiple supervisory controllers simultaneously."
            )
        else:
            overlaps.append(
                f"Multi-controller InFlightPulseMonitor subscription across {cited}; verify outer "
                f"slow-loop thresholds stay strictly coarser than inner fast-loop thresholds."
            )

    for sub in subscriptions:
        ctrl_layer = layer_by_controller.get(sub.controller_id, "")
        if (
            sub.signal_family == "peer_controller_event"
            and "inner_watchdog_intervention_published" in sub.signal_detail
        ):
            has_inner_watchdog = any(
                lc.role_name == "Watchdog" and lc.layer_label in ("inner", "companion")
                for lc in lifecycles
            )
            if has_inner_watchdog or ctrl_layer in ("outer", "primary"):
                overlaps.append(
                    f"Cascading dual-layer wakeup (`{sub.controller_id}` at `{sub.source_location}`): "
                    f"subscribes to `inner_watchdog_intervention_published` and "
                    f"`inner_kick_respawn_published`, so an inner anomaly wakes inner `Watchdog` and "
                    f"its resulting intervention immediately triggers a second outer `Supervisor` wakeup."
                )

        if (
            sub.signal_family == "pool_progress_delta"
            and "[clamped to 1 at " in sub.effective_gate_expr
        ):
            overlaps.append(
                f"Slow-loop single-event wakeup downshift (`{sub.controller_id}` at "
                f"`{sub.source_location}`): `{sub.effective_gate_expr}` while "
                f"`evaluate_wakeup_reasons` counts `settled_delta + failed_delta + stage_delta`, "
                f"waking outer supervision on every intermediate stage screening or failed attempt."
            )

    return tuple(dict.fromkeys(overlaps))


# ------------------------------------------------------------------
# Cross-state shared artifact, validation hook & telemetry Def-Use extraction
# ------------------------------------------------------------------


def is_noop_validation_method(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return `True` when a `validate_*` hook performs no check unless an external overlay overrides it."""
    for stmt in fn_node.body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Assign) and all(
            isinstance(t, ast.Name) and t.id in ("_", "overlay") for t in stmt.targets
        ):
            continue
        if isinstance(stmt, ast.Return) and (
            stmt.value is None
            or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
        ):
            continue
        if (
            isinstance(stmt, ast.If)
            and "overlay" in ast.unparse(stmt.test)
            and not stmt.orelse
            and all("invoke_overlay_hook" in ast.unparse(inner) for inner in stmt.body)
        ):
            continue
        return False
    return True


def classify_validation_method_strength(
    workflow_cls: type[BaseWorkflow],
    hook_name: str,
    unit_modules: Sequence[ParsedModuleRecord],
) -> tuple[ArtifactValidationStrength, str]:
    """Classify `workflow_cls.<hook_name>` non-overlay validation strength from cached index."""
    method = getattr(workflow_cls, hook_name, None)
    if not callable(method):
        return ("unvalidated_optional", workflow_cls.__name__)
    target_fn = getattr(method, "__func__", method)
    src_file: Path | None = None
    with suppress(OSError, TypeError):
        raw_src = inspect.getsourcefile(target_fn)
        if raw_src:
            src_file = Path(raw_src).resolve()
    parsed = (
        next((m for m in unit_modules if m.path == src_file), None)
        if src_file is not None
        else None
    )
    if parsed is None and src_file is not None:
        parsed = load_parsed_module(src_file)
    if parsed is not None:
        owner_cls_name = target_fn.__qualname__.split(".", 1)[0]
        for fn in parsed.functions_by_name.get(hook_name, ()):
            if fn.class_name == owner_cls_name:
                loc = f"{parsed.display_path}:{fn.lineno}"
                if fn.is_noop_validator:
                    return ("noop_default_hook", loc)
                if fn.has_raise:
                    return ("typed_schema_and_value_check", loc)
                return ("file_existence_or_hash_only", loc)
    return ("unvalidated_optional", workflow_cls.__name__)


def collect_template_variable_map(
    unit: WorkflowIntrospectionUnit,
) -> dict[str, tuple[set[str], str]]:
    """Map `<state_label>` -> `(referenced_jinja_vars_and_literals, template_rel)` for `unit`."""
    if not unit.prompts_dirs:
        return {}
    env = get_cached_prompt_environment(unit.prompts_dirs)
    state_vars: dict[str, tuple[set[str], str]] = {}
    for graph in unit.state_graphs:
        for state, spec in graph.specs.items():
            if not spec.template:
                continue
            tokens: set[str] = set()
            with suppress(TemplateError, OSError):
                chain = collect_template_chain_asts(env, spec.template)
                for tree in chain:
                    tokens.update(meta.find_undeclared_variables(tree))
                if env.loader is not None:
                    raw_src = env.loader.get_source(env, spec.template)[0]
                    for tracked in TRACKED_SHARED_FILENAMES:
                        if tracked in raw_src:
                            tokens.add(tracked)
            state_vars[str(state)] = (tokens, spec.template)
    return state_vars


def extract_artifact_dataflows(
    units: Sequence[WorkflowIntrospectionUnit],
    modules_by_unit: Mapping[int, tuple[ParsedModuleRecord, ...]],
) -> tuple[ArtifactDataflowEdge, ...]:
    """Trace cross-state Def-Use edges across task units, companion Checkers, and telemetry headers."""
    edges: list[ArtifactDataflowEdge] = []

    task_unit_indices = [
        idx
        for idx, u in enumerate(units)
        if getattr(u.workflow_obj, "owns_exploration_pool", True)
        and hasattr(u.workflow_obj, "target_profile_path")
    ]
    if not task_unit_indices:
        task_unit_indices = [
            idx
            for idx, u in enumerate(units)
            if u.state_graphs and getattr(u.workflow_obj, "owns_exploration_pool", True)
        ]

    checker_units = [(idx, u) for idx, u in enumerate(units) if "Checker" in u.role_instances]
    telemetry_mod = load_parsed_module(Path(inspect.getfile(telemetry_header)).resolve())

    for task_idx in task_unit_indices:
        task_unit = units[task_idx]
        task_modules = modules_by_unit[task_idx]
        wf_cls = type(task_unit.workflow_obj)
        state_by_tool: dict[str, list[str]] = {}
        for graph in task_unit.state_graphs:
            for state, spec in graph.specs.items():
                for tool_name in spec.exit_tools:
                    state_by_tool.setdefault(tool_name, []).append(str(state))

        for hook_name, exit_tool in VALIDATION_HOOK_SPECS:
            if not hasattr(wf_cls, hook_name):
                continue
            strength, hook_loc = classify_validation_method_strength(
                wf_cls, hook_name, task_modules
            )
            call_locs = [
                loc for mod in task_modules for loc in mod.method_call_sites.get(hook_name, ())
            ]
            gated_states = tuple(dict.fromkeys(state_by_tool.get(exit_tool, (exit_tool,))))
            omitted = (
                (f"{task_unit.workflow_name}::{exit_tool}",)
                if strength == "noop_default_hook"
                else ()
            )
            edges.append(
                ArtifactDataflowEdge(
                    channel_name=f"{wf_cls.__name__}.{hook_name}",
                    channel_kind="validation_hook",
                    producer_states=gated_states,
                    validation_strength=strength,
                    consumer_states=(f"exit_gate:{exit_tool}",),
                    omitted_gatekeepers=omitted,
                    evidence_locations=tuple(dict.fromkeys((hook_loc, *call_locs))),
                )
            )

        if hasattr(task_unit.workflow_obj, "target_profile_path"):
            tpl_vars = collect_template_variable_map(task_unit)
            pub_batch_tokens, pub_batch_loc = inspect_checker_publication_batch_tokens(
                checker_units, modules_by_unit
            )
            header_chain = collect_intra_module_callee_closure(
                telemetry_mod, ("build_zero_prose_telemetry_header",)
            )
            telemetry_tokens = set(header_chain.tokens) | (
                set(telemetry_mod.markdown_literals) if telemetry_mod else set()
            )
            telemetry_loc = resolve_function_location(
                telemetry_mod, "build_zero_prose_telemetry_header"
            )

            shared_specs = (
                (
                    "shared/target_profile.md",
                    ("target_profile_path", "target_profile.md"),
                    ("study_primary",),
                    "complete_primary_study",
                    True,
                    "file_existence_or_hash_only",
                ),
                (
                    "shared/research_corpus.md",
                    ("research_corpus_path", "research_corpus.md"),
                    ("study_primary",),
                    "complete_primary_study",
                    True,
                    "file_existence_or_hash_only",
                ),
                (
                    "shared/reference_landmarks.json",
                    (
                        "reference_landmarks_path",
                        "reference_landmarks.json",
                        "reference_landmarks_filename",
                    ),
                    ("study_primary", "Coordinator::submit_task"),
                    "complete_primary_study",
                    True,
                    "typed_schema_and_value_check",
                ),
                (
                    "shared/experiment_runbook.md",
                    ("runbook_path", "experiment_runbook.md"),
                    ("study_environment",),
                    "complete_environment_study",
                    True,
                    "file_existence_or_hash_only",
                ),
                (
                    "shared/operator_intent.md",
                    ("operator_intent_path", "operator_intent.md", "operator_intent_file_path"),
                    ("Coordinator::submit_task",),
                    "submit_task",
                    True,
                    "typed_schema_and_value_check",
                ),
            )
            for (
                channel_name,
                match_tokens,
                producers,
                producer_tool,
                expected_in_checker,
                strength_val,
            ) in shared_specs:
                token_set = set(match_tokens)
                consumers = [
                    state_name
                    for state_name, (vars_set, _) in tpl_vars.items()
                    if state_name not in producers and (vars_set & token_set)
                ]
                if pub_batch_tokens & token_set:
                    consumers.append("Checker::verify_publication_batch")
                if telemetry_tokens & token_set:
                    consumers.append("Oversight::ZeroProseTelemetryHeader")

                omitted_gates: list[str] = []
                evidence_locs = [
                    f"{mod.display_path}:{fn.lineno}"
                    for mod in task_modules
                    for fn in mod.functions_by_name.get(producer_tool, ())
                ]
                if expected_in_checker and pub_batch_loc and not (pub_batch_tokens & token_set):
                    omitted_gates.append("Checker::verify_publication_batch")
                    evidence_locs.append(pub_batch_loc)
                if telemetry_loc and (telemetry_tokens & token_set):
                    evidence_locs.append(telemetry_loc)

                edges.append(
                    ArtifactDataflowEdge(
                        channel_name=channel_name,
                        channel_kind="shared_file",
                        producer_states=producers,
                        validation_strength=cast(ArtifactValidationStrength, strength_val),
                        consumer_states=tuple(dict.fromkeys(consumers)),
                        omitted_gatekeepers=tuple(omitted_gates),
                        evidence_locations=tuple(dict.fromkeys(evidence_locs)),
                    )
                )

    if telemetry_mod is not None and task_unit_indices:
        header_chain = collect_intra_module_callee_closure(
            telemetry_mod, ("build_zero_prose_telemetry_header",)
        )
        frontier_chain = collect_intra_module_callee_closure(
            telemetry_mod, ("summarize_frontier_ledger",)
        )
        frontier_loc = frontier_chain.root_location or telemetry_mod.display_path
        header_loc = header_chain.root_location or telemetry_mod.display_path

        metric_target_fields = set(MetricTarget.model_fields)
        has_external_floor_field = any(
            tok in field_name
            for field_name in metric_target_fields
            for tok in ("floor", "ceiling", "external", "sota", "upper_bound")
        )
        floor_anchor_tokens = {
            "landmarks",
            "evaluate_landmark_gaps",
            "vs_floor",
            "vs_target",
            "read_reference_landmarks",
            "reference_landmarks_filename",
            "external_floor",
            "target_profile",
            "theoretical_ceiling",
            "external_baseline",
        }
        frontier_projects_floor = has_external_floor_field or bool(
            frontier_chain.tokens & floor_anchor_tokens
        )
        header_projects_floor = has_external_floor_field or bool(
            header_chain.tokens & floor_anchor_tokens
        )
        watchdog_units = [(idx, u) for idx, u in enumerate(units) if "Watchdog" in u.role_instances]
        watchdog_checks_floor = any(
            (
                {
                    "count_settled_candidates_behind_external_reference",
                    "read_reference_landmarks",
                    "evaluate_landmark_gaps",
                }
                & (fn.called_names | fn.names_lower)
            )
            for wd_idx, _ in watchdog_units
            for mod in modules_by_unit.get(wd_idx, ())
            for fn in mod.functions
        )

        floor_consumers: list[str] = []
        omitted_floor_gates: list[str] = []
        if frontier_projects_floor:
            floor_consumers.append("Oversight::summarize_frontier_ledger")
        else:
            omitted_floor_gates.append("Oversight::summarize_frontier_ledger(#0_only)")
        if header_projects_floor:
            floor_consumers.append("Oversight::build_zero_prose_telemetry_header")
        else:
            omitted_floor_gates.append("Oversight::build_zero_prose_telemetry_header(#0_only)")
        if watchdog_units:
            if watchdog_checks_floor:
                floor_consumers.append(
                    "Watchdog::count_settled_candidates_behind_external_reference"
                )
            else:
                omitted_floor_gates.append(
                    "Watchdog::compute_settled_since_primary_advance(#0_only)"
                )

        projects_external_floor = frontier_projects_floor and header_projects_floor
        edges.append(
            ArtifactDataflowEdge(
                channel_name="external_floor_and_ceiling_anchor",
                channel_kind="telemetry_projection",
                producer_states=(
                    "study_primary(shared/target_profile.md)",
                    "shared/reference_landmarks.json",
                ),
                validation_strength=(
                    "typed_schema_and_value_check"
                    if projects_external_floor
                    else "unvalidated_optional"
                ),
                consumer_states=tuple(floor_consumers),
                omitted_gatekeepers=tuple(omitted_floor_gates),
                evidence_locations=tuple(dict.fromkeys((frontier_loc, header_loc))),
            )
        )

        spend_breakdown_tokens = {"compute_oversight_spend_breakdown", "oversight_role_names"}
        projects_role_spend_split = bool(
            "by_role" in header_chain.attributes_lower
            or (header_chain.tokens & spend_breakdown_tokens)
        )
        has_combined_spend = any(
            "combined_spend_telemetry" in mod.functions_by_name
            for mods in modules_by_unit.values()
            for mod in mods
        )
        spend_consumers: list[str] = []
        if projects_role_spend_split:
            spend_consumers.append("Oversight::build_zero_prose_telemetry_header")
        if has_combined_spend:
            spend_consumers.append(
                "Supervisor_and_Checker::combined_spend_telemetry(workers_vs_oversight)"
            )
        edges.append(
            ArtifactDataflowEdge(
                channel_name="supervisory_vs_worker_spend_split(usage.by_role)",
                channel_kind="telemetry_projection",
                producer_states=("SessionUsageSummary.by_role",),
                validation_strength="typed_schema_and_value_check",
                consumer_states=tuple(spend_consumers),
                omitted_gatekeepers=(
                    ()
                    if projects_role_spend_split
                    else ("Oversight::build_zero_prose_telemetry_header",)
                ),
                evidence_locations=(header_loc,),
            )
        )

    return tuple(edges)


def inspect_checker_publication_batch_tokens(
    checker_units: Sequence[tuple[int, WorkflowIntrospectionUnit]],
    modules_by_unit: Mapping[int, tuple[ParsedModuleRecord, ...]],
) -> tuple[set[str], str]:
    """Extract symbols, literals, and module constants across `verify_publication_batch` callees."""
    for unit_idx, _ in checker_units:
        for mod in modules_by_unit.get(unit_idx, ()):
            closure = collect_intra_module_callee_closure(mod, ("verify_publication_batch",))
            if closure.visited_functions:
                return set(closure.tokens), closure.root_location
    return set(), ""


# ------------------------------------------------------------------
# Zero-magic topological advisory synthesis
# ------------------------------------------------------------------


def role_supports_observe_action(
    unit_by_key: Mapping[tuple[str, str], WorkflowIntrospectionUnit],
    workflow_name: str,
    role_name: str,
) -> bool:
    """Return `True` when `role_name` has an MCP submission tool accepting `action='observe'`."""
    unit = unit_by_key.get((workflow_name, role_name))
    if unit is None:
        return False
    schemas = unit.role_schemas.get(role_name, {})
    for tool_meta in schemas.values():
        raw_json = str(tool_meta.get("parameters", ""))
        if "'observe'" in raw_json or '"observe"' in raw_json:
            return True
    return False


def synthesize_topological_advisories(
    *,
    lifecycles: Sequence[RoleLifecycleSummary],
    subscriptions: Sequence[WakeupSubscriptionFact],
    overlaps: Sequence[str],
    dataflows: Sequence[ArtifactDataflowEdge],
    units: Sequence[WorkflowIntrospectionUnit],
) -> tuple[str, ...]:
    """Generate zero-threshold structural advisories from extracted control and Def-Use IR."""
    advisories: list[str] = []
    unit_by_key: dict[tuple[str, str], WorkflowIntrospectionUnit] = {
        (u.workflow_name, role_name): u for u in units for role_name in u.role_instances
    }
    subs_by_controller: dict[str, list[WakeupSubscriptionFact]] = {}
    for sub in subscriptions:
        subs_by_controller.setdefault(sub.controller_id, []).append(sub)

    for lc in lifecycles:
        ctrl_id = lc.controller_id
        ctrl_subs = subs_by_controller.get(ctrl_id, ())
        has_periodic_or_pulse = any(
            s.signal_family in ("periodic_timer", "inflight_pulse") for s in ctrl_subs
        )
        if (
            lc.continuity_kind == "unconditional_per_turn_reset"
            and has_periodic_or_pulse
            and role_supports_observe_action(unit_by_key, lc.workflow_name, lc.role_name)
        ):
            sites = ", ".join(f"`{s}`" for s in lc.reset_call_sites) or "driver loop"
            advisories.append(
                f"[control-ir::{ctrl_id}] Unconditional per-turn `reset_conversation()` ({sites}) "
                f"is paired with periodic/pulse wakeups and an `action='observe'` branch, wiping "
                f"prompt KV cache and forcing cold-start disk re-reads after every routine check-in."
            )

    for overlap in overlaps:
        advisories.append(f"[control-ir::wakeup-overlap] {overlap}")

    for edge in dataflows:
        if (
            edge.channel_kind == "validation_hook"
            and edge.validation_strength == "noop_default_hook"
            and "validate_exploration_submission" in edge.channel_name
        ):
            locs = ", ".join(f"`{loc}`" for loc in edge.evidence_locations)
            advisories.append(
                f"[dataflow-ir::{edge.channel_name}] Default hook is a no-op ({locs}); "
                f"candidates exit `{', '.join(edge.producer_states)}` into full evaluation "
                f"without structural probe or output-behavior verification unless overridden."
            )
        elif (
            edge.channel_kind == "shared_file"
            and "Checker::verify_publication_batch" in edge.omitted_gatekeepers
        ):
            locs = ", ".join(f"`{loc}`" for loc in edge.evidence_locations)
            advisories.append(
                f"[dataflow-ir::{edge.channel_name}] Produced in `{', '.join(edge.producer_states)}` "
                f"but omitted from `Checker::verify_publication_batch` ({locs}), leaving fresh blind "
                f"promotion reviews unaware of upstream external baseline floors and probe targets."
            )
        elif edge.channel_kind == "telemetry_projection" and edge.omitted_gatekeepers:
            locs = ", ".join(f"`{loc}`" for loc in edge.evidence_locations)
            advisories.append(
                f"[dataflow-ir::{edge.channel_name}] Disconnected from "
                f"`{', '.join(edge.omitted_gatekeepers)}` ({locs})."
            )

    return tuple(dict.fromkeys(advisories))
