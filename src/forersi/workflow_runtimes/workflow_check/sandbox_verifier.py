# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sandbox workflow instantiation, dual-layer outer/inner coupling, and Layer-1 check orchestration."""

from __future__ import annotations

import inspect
import json
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from forersi.config import AgentConfig, WorkflowConfig
from forersi.workflow_runtimes import loader
from forersi.workflow_runtimes.agent_scheduler import infer_model_family
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow, ReferenceSession
from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.state_graph import discover_workflow_state_graphs
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .cross_sections import (
    CompanionSidecarSpec,
    collect_check_context_documents,
    render_neutral_cross_sections,
    snapshot_reference_reality_in_sandbox,
)
from .graph_contracts import (
    match_role_for_graph,
    summarize_companion_turn_gates,
    summarize_state_graph,
    verify_state_graph,
)
from .models import StateGraphSummary, WorkflowCheckBundle
from .orchestration_ir import (
    WorkflowIntrospectionUnit,
    extract_orchestration_ir,
    infer_role_continuity_policy,
)
from .schema_and_ast import (
    audit_rendered_prompt_tool_drift,
    extract_and_lint_mcp_schemas,
    verify_workflow_templates_ast,
)

__all__ = [
    "verify_all_builtin_workflows",
    "verify_workflow_contracts",
]

COMPANION_SIDECAR_MAP: Mapping[str, str] = {
    "Checker": "sidecar-checker",
    "Watchdog": "sidecar-watchdog",
}
META_SUPERVISION_TOOL_MARKERS: frozenset[str] = frozenset(
    {
        "attach_inner_session",
        "replace_inner_watchdog",
        "switch_inner_workflow",
    }
)
MODEL_TOKEN_RE = re.compile(
    r"\b(gemini-[a-z0-9.-]+|claude-[a-z0-9.-]+|gpt-[a-z0-9.-]+|o[134]-[a-z0-9.-]+)\b",
    re.IGNORECASE,
)
TASK_WORKFLOW_SPEC_RE = re.compile(
    r"(?:--workflow\s+|inner[ _-]workflow\s*[:=]\s*`?|`)(task-[a-z0-9_-]+|[A-Za-z0-9_./-]+/workflow\.py|[A-Za-z0-9_./-]+)",
    re.IGNORECASE,
)
HYGIENE_VIOLATIONS_CACHE: dict[tuple[Path, int], tuple[str, ...]] = {}


@dataclass(frozen=True, slots=True)
class LoadedWorkflowVerification:
    """Internal result pairing a `WorkflowCheckBundle` with live sandbox introspection units."""

    bundle: WorkflowCheckBundle
    session_directory: Path
    units: tuple[WorkflowIntrospectionUnit, ...]


def verify_workflow_contracts(
    workflow_spec: str | Path,
    *,
    task_file: Path | None = None,
    reference_directories: Sequence[Path] = (),
    skills: Sequence[str] = (),
    inner_workflow_spec: str | Path | None = None,
) -> WorkflowCheckBundle:
    """Verify any ForeRSI workflow package inside an isolated temporary sandbox (0 LLM tokens).

    Called by `forersi check`, `WorkflowCheckApp`, `RsiDefaultWorkflow`, and `scripts/verify_local.py`.

    Verification flow:
        canonicalize spec & load workflow class --> resolve actual `package_dir`
          --> instantiate primary workflow + declared companion sidecars in temp sandbox
          --> when outer meta-workflow supervises an inner workflow, instantiate coupled inner
              workflow + inner `sidecar-checker` & `sidecar-watchdog` in the same temp sandbox
          --> extract & lint live FastMCP schemas --> verify `StateGraph` reachability & liveness
          --> parse `.j2` AST chains --> byte-copy `--reference` `lineage.sqlite3` (`+ -wal`)
              into sandbox `ref_snapshots/` (zero touch on `--reference`) & AST-check `shared/*.py`
          --> render `M0..M3` cross-sections + extract Python control-loop & Def-Use IR
    """
    canonical_spec = loader.canonicalize_workflow_spec(str(workflow_spec).strip())
    prior_no_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        workflow_cls = loader.load_workflow_class(canonical_spec)
        with tempfile.TemporaryDirectory(prefix="frsi-wf-check-") as sandbox:
            sandbox_path = Path(sandbox).resolve()
            return verify_loaded_workflow(
                workflow_cls,
                canonical_spec,
                workflow_cls.workflow_name,
                sandbox_path,
                task_file=task_file,
                reference_directories=reference_directories,
                skills=skills,
                inner_workflow_spec=inner_workflow_spec,
                allow_inner_coupling=True,
            ).bundle
    finally:
        sys.dont_write_bytecode = prior_no_bytecode


def verify_all_builtin_workflows() -> dict[str, WorkflowCheckBundle]:
    """Verify every built-in workflow discovered by `discover_builtin_workflows()`."""
    results: dict[str, WorkflowCheckBundle] = {}
    prior_no_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        with tempfile.TemporaryDirectory(prefix="frsi-builtin-check-") as sandbox:
            sandbox_root = Path(sandbox).resolve()
            for workflow_name in sorted(loader.discover_builtin_workflows()):
                workflow_sandbox = sandbox_root / workflow_name
                workflow_sandbox.mkdir(parents=True, exist_ok=True)
                workflow_cls = loader.load_workflow_class(workflow_name)
                results[workflow_name] = verify_loaded_workflow(
                    workflow_cls,
                    workflow_name,
                    workflow_name,
                    workflow_sandbox,
                    allow_inner_coupling=True,
                ).bundle
    finally:
        sys.dont_write_bytecode = prior_no_bytecode
    return results


def verify_loaded_workflow(
    workflow_cls: type[BaseWorkflow],
    workflow_spec: str,
    workflow_name: str,
    sandbox_root: Path,
    task_file: Path | None = None,
    reference_directories: Sequence[Path] = (),
    *,
    skills: Sequence[str] = (),
    inner_workflow_spec: str | Path | None = None,
    allow_inner_coupling: bool = True,
    layer_prefix: str = "primary",
) -> LoadedWorkflowVerification:
    """Run workflow-neutral Layer-1 hygiene, schema lint, AST audit, IR extraction, and renders."""
    outputs_dir = sandbox_root / "outputs"
    cache_dir = sandbox_root / "cache"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Stage: synthesize sandbox-local stub reference sessions so `WorkflowRunner` never opens or
    # mutates SQLite / `.host-location.json` files inside the caller's real `--reference` folders,
    # while preserving each reference's recorded workflow spec for coupled outer/inner resolution.
    reference_names: list[str] = []
    reference_workflow_specs: list[str] = []
    recorded_specs_by_ref: dict[Path, str | None] = {}
    resolved_reference_sessions: list[ReferenceSession] = []
    for idx, ref_dir in enumerate(reference_directories, start=1):
        resolved_ref = ref_dir.expanduser().resolve()
        if not resolved_ref.is_dir():
            continue
        recorded_spec = read_recorded_session_workflow_spec(resolved_ref)
        recorded_specs_by_ref[resolved_ref] = recorded_spec
        if recorded_spec:
            reference_workflow_specs.append(recorded_spec)
        stub_name = f"ref-{idx}"
        stub_dir = (outputs_dir / stub_name).resolve()
        stub_runtime = stub_dir / "runtime"
        stub_runtime.mkdir(parents=True, exist_ok=True)
        (stub_runtime / "workflow.json").write_text(
            json.dumps(
                {
                    "session_name": stub_name,
                    "workflow_name": recorded_spec or "task-default",
                    "workflow_spec": recorded_spec or "task-default",
                    "state": "stopped",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        reference_names.append(stub_name)
        resolved_reference_sessions.append(
            ReferenceSession(name=resolved_ref.name, directory=stub_dir)
        )

    task_text = ""
    if task_file is not None and task_file.expanduser().is_file():
        task_path = task_file.expanduser().resolve()
        task_text = task_path.read_text(encoding="utf-8", errors="replace")
    else:
        task_path = sandbox_root / "task.md"
        task_path.write_text("# Check Task\n\nVerify workflow contracts.\n", encoding="utf-8")

    violations: list[str] = []
    advisories: list[str] = []
    package_dir = resolve_workflow_package_dir(workflow_cls, workflow_spec)

    if package_dir is not None and package_dir.is_dir():
        pkg_mtime = package_dir.stat().st_mtime_ns
        hygiene_key = (package_dir, pkg_mtime)
        cached_hygiene = HYGIENE_VIOLATIONS_CACHE.get(hygiene_key)
        if cached_hygiene is None:
            cached_hygiene = tuple(
                check_workflow_hygiene(package_dir, knowledge_source="builtin").violations
            )
            HYGIENE_VIOLATIONS_CACHE[hygiene_key] = cached_hygiene
        for item in cached_hygiene:
            violations.append(f"[{workflow_name}::hygiene] {item}")

    workflow_obj = instantiate_sandbox_workflow(
        workflow_cls=workflow_cls,
        workflow_name=workflow_name,
        task_path=task_path,
        reference_names=tuple(reference_names),
        skills=tuple(skills),
        outputs_dir=outputs_dir,
        cache_dir=cache_dir,
    )
    if resolved_reference_sessions:
        workflow_obj.bind_reference_sessions(tuple(resolved_reference_sessions))

    probe_agent_config = AgentConfig(harness="pi", model="gpt-5.4")
    role_schemas: dict[str, dict[str, dict[str, Any]]] = {}
    role_instances: dict[str, BaseAgent] = {}
    own_role_schemas: dict[str, dict[str, dict[str, Any]]] = {}
    mcp_tool_count = 0

    for role_name, role_cls in workflow_obj.agent_roles.items():
        if role_name == "Coordinator":
            workgroup = workflow_obj.workgroups.global_workgroup
        else:
            workgroup = workflow_obj.workgroups.ensure(f"{role_name.lower()}s")
        instance = role_cls(
            f"{role_name.lower()}-1",
            workgroup,
            probe_agent_config,
            workflow=workflow_obj,
        )
        role_instances[role_name] = instance
        schemas, schema_issues = extract_and_lint_mcp_schemas(workflow_name, role_name, instance)
        mcp_tool_count += len(schemas)
        violations.extend(schema_issues)
        role_schemas[role_name] = schemas
        own_role_schemas[role_name] = schemas

    active_prompts_fn = getattr(workflow_obj, "active_prompts_dirs", None)
    raw_prompt_dirs = (
        active_prompts_fn() if callable(active_prompts_fn) else workflow_obj.prompts_dirs
    )
    prompts_dirs = tuple(Path(p).resolve() for p in raw_prompt_dirs)

    uses_resident_coord = bool(
        getattr(workflow_cls, "uses_resident_coordinator", False)
        and getattr(workflow_obj, "attached_parent", None) is None
    )
    raw_state_graphs = discover_workflow_state_graphs(
        workflow_cls,
        package_dir,
        workflow_obj=workflow_obj,
    )
    filtered_graphs = []
    graph_summaries: list[StateGraphSummary] = []
    for graph in raw_state_graphs:
        matched_role, matched_tools = match_role_for_graph(graph, role_schemas)
        if (
            matched_role == "Coordinator" or graph.name.lower().startswith("coordinator/")
        ) and not uses_resident_coord:
            continue
        filtered_graphs.append(graph)
        if matched_tools is not None:
            violations.extend(verify_state_graph(graph, matched_tools))
        graph_summaries.append(summarize_state_graph(graph, matched_role, workflow_name))
    state_graphs = tuple(filtered_graphs)

    lower_role_schemas = {role.lower(): schemas for role, schemas in role_schemas.items()}
    templates_checked, branches_checked, ast_violations, ast_advisories = (
        verify_workflow_templates_ast(workflow_name, prompts_dirs, lower_role_schemas)
    )
    violations.extend(ast_violations)
    advisories.extend(ast_advisories)

    # Stage: mount declared companion sidecars (`Checker`, `Watchdog`) and bind honest continuity.
    companion_specs, sidecar_v, sidecar_a = mount_companion_sidecars(
        workflow_obj=workflow_obj,
        workflow_name=workflow_name,
        task_path=task_path,
        prompts_dirs=prompts_dirs,
        sandbox_root=sandbox_root,
        cache_dir=cache_dir,
        probe_agent_config=probe_agent_config,
        role_schemas=role_schemas,
    )
    violations.extend(sidecar_v)
    advisories.extend(sidecar_a)

    companion_workflows: list[str] = []
    for spec in companion_specs:
        companion_workflows.append(spec.sidecar_name)
        mcp_tool_count += len(role_schemas.get(spec.role_name, {}))
        templates_checked += spec.templates_checked
        branches_checked += spec.branches_checked
        if spec.graph_summary is not None:
            graph_summaries.append(spec.graph_summary)

    # Stage: when verifying an outer meta-workflow (e.g. `rsi-default`), assemble the coupled
    # inner task workflow + inner `sidecar-checker` & `sidecar-watchdog` inside the same sandbox.
    coupled_verification: LoadedWorkflowVerification | None = None
    if allow_inner_coupling:
        resolved_inner_spec = resolve_effective_inner_workflow_spec(
            workflow_cls=workflow_cls,
            workflow_obj=workflow_obj,
            workflow_name=workflow_name,
            role_schemas=role_schemas,
            task_text=task_text,
            reference_workflow_specs=tuple(reference_workflow_specs),
            explicit_inner_spec=inner_workflow_spec,
        )
        if resolved_inner_spec is not None:
            coupled_verification, coupled_warnings = instantiate_coupled_inner_verification(
                inner_spec=resolved_inner_spec,
                outer_workflow_name=workflow_name,
                outer_workflow_obj=workflow_obj,
                sandbox_root=sandbox_root,
                task_file=task_file,
                reference_directories=reference_directories,
                skills=(
                    *skills,
                    *(str(skill.directory) for skill in workflow_obj.session_skills),
                ),
                has_explicit_references=bool(reference_names),
                fallback_on_reference_error=(inner_workflow_spec is None),
            )
            advisories.extend(coupled_warnings)
            if coupled_verification is not None:
                violations.extend(
                    f"[coupled-inner::{v}]" if not v.startswith("[") else v
                    for v in coupled_verification.bundle.violations
                )
            elif inner_workflow_spec is not None or not reference_workflow_specs:
                violations.append(
                    f"[coupled-inner] Failed to instantiate resolved inner workflow `{resolved_inner_spec}`."
                )

    effective_layer = "outer" if coupled_verification is not None else layer_prefix
    companion_layer = "inner" if layer_prefix == "inner" else "companion"
    own_units: list[WorkflowIntrospectionUnit] = [
        WorkflowIntrospectionUnit(
            layer_label=effective_layer,
            workflow_name=workflow_name,
            workflow_obj=workflow_obj,
            package_dir=package_dir,
            prompts_dirs=prompts_dirs,
            state_graphs=state_graphs,
            role_instances=role_instances,
            role_schemas=own_role_schemas,
        )
    ]
    for spec in companion_specs:
        own_units.append(
            WorkflowIntrospectionUnit(
                layer_label=companion_layer,
                workflow_name=spec.sidecar_name,
                workflow_obj=spec.sidecar_obj,
                package_dir=spec.package_dir,
                prompts_dirs=tuple(Path(p).resolve() for p in spec.sidecar_obj.prompts_dirs),
                state_graphs=(),
                role_instances={spec.role_name: spec.agent_instance},
                role_schemas={spec.role_name: role_schemas.get(spec.role_name, {})},
            )
        )

    all_ir_units: tuple[WorkflowIntrospectionUnit, ...] = (
        (*own_units, *coupled_verification.units)
        if coupled_verification is not None
        else tuple(own_units)
    )

    reference_snapshots = ()
    sandbox_ref_copies: tuple[tuple[str, Path], ...] = ()
    if layer_prefix != "inner" and reference_directories:
        reference_snapshots, sandbox_ref_copies, ref_v, ref_a = (
            snapshot_reference_reality_in_sandbox(
                reference_directories,
                sandbox_root / "ref_snapshots",
                recorded_specs=recorded_specs_by_ref,
            )
        )
        violations.extend(ref_v)
        advisories.extend(ref_a)

    cross_sections, render_v, render_a = render_neutral_cross_sections(
        workflow_obj=workflow_obj,
        workflow_name=workflow_name,
        task_path=task_path,
        prompts_dirs=prompts_dirs,
        state_graphs=state_graphs,
        role_instances=role_instances,
        role_schemas=role_schemas,
        companion_specs=companion_specs,
        has_explicit_references=bool(reference_names),
        drift_auditor=audit_rendered_prompt_tool_drift,
        sandbox_reference_copies=sandbox_ref_copies,
    )
    violations.extend(render_v)
    advisories.extend(render_a)

    if layer_prefix == "inner":
        role_lifecycles = ()
        wakeup_subscriptions = ()
        wakeup_overlaps = ()
        artifact_dataflows = ()
        context_documents = ()
    else:
        ir_report = extract_orchestration_ir(all_ir_units)
        advisories.extend(ir_report.advisories)
        role_lifecycles = ir_report.role_lifecycles
        wakeup_subscriptions = ir_report.wakeup_subscriptions
        wakeup_overlaps = ir_report.wakeup_overlaps
        artifact_dataflows = ir_report.artifact_dataflows

        if task_text:
            families = {
                infer_model_family("", token) for token in MODEL_TOKEN_RE.findall(task_text)
            } - {"unknown"}
            if len(families) == 1 and re.search(r"\bchecker\b|盲审", task_text, re.IGNORECASE):
                only_family = next(iter(families))
                task_label = task_file.name if task_file is not None else "task.md"
                advisories.append(
                    f"[{task_label}] Blind Checker requested while models share `{only_family}`."
                )

        active_task = task_file if (task_file is not None and task_file.is_file()) else None
        context_documents = collect_check_context_documents(active_task, reference_directories)

    bundle = WorkflowCheckBundle(
        workflow_name=workflow_name,
        workflow_spec=workflow_spec,
        templates_checked=templates_checked,
        branches_checked=branches_checked,
        mcp_tools_checked=mcp_tool_count,
        violations=tuple(dict.fromkeys(violations)),
        advisories=tuple(dict.fromkeys(advisories)),
        mcp_schemas=role_schemas,
        cross_sections=cross_sections,
        package_dir=package_dir,
        companion_workflows=tuple(companion_workflows),
        state_graphs=tuple(graph_summaries),
        context_documents=context_documents,
        reference_snapshots=reference_snapshots,
        coupled_inner_bundle=(
            coupled_verification.bundle if coupled_verification is not None else None
        ),
        role_lifecycles=role_lifecycles,
        wakeup_subscriptions=wakeup_subscriptions,
        wakeup_overlaps=wakeup_overlaps,
        artifact_dataflows=artifact_dataflows,
    )
    return LoadedWorkflowVerification(
        bundle=bundle,
        session_directory=workflow_obj.session_directory,
        units=all_ir_units,
    )


# ------------------------------------------------------------------
# Dual-layer inner workflow resolution & coupled sandbox mounting
# ------------------------------------------------------------------


def read_recorded_session_workflow_spec(session_dir: Path) -> str | None:
    """Read active overlay directory or host workflow spec from `<session>/runtime/` without mutation."""
    runtime_dir = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
    active_wf_file = runtime_dir / "active_workflow.json"
    if active_wf_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(active_wf_file.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping) and payload.get("status") == "active":
                wf_dir = str(payload.get("workflow_dir") or "").strip()
                if wf_dir and Path(wf_dir).expanduser().is_dir():
                    return str(Path(wf_dir).expanduser().resolve())
                host_spec = str(payload.get("host_workflow_spec") or "").strip()
                if host_spec and host_spec != "generic":
                    return host_spec

    record_file = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
    if record_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                for key in ("workflow_spec", "workflow_name"):
                    raw_val = str(payload.get(key) or "").strip()
                    if raw_val and raw_val != "generic":
                        return raw_val
    return None


def is_loadable_inner_candidate(spec: str, *, outer_workflow_name: str) -> str | None:
    """Return canonicalized workflow spec if `spec` loads cleanly and differs from `outer_workflow_name`."""
    cleaned = spec.strip().strip("`'\".,;:()")
    if not cleaned or cleaned in ("generic", outer_workflow_name) or cleaned.startswith("sidecar-"):
        return None
    with suppress(Exception):
        canonical = loader.canonicalize_workflow_spec(cleaned)
        cls = loader.load_workflow_class(canonical)
        if cls.workflow_name != outer_workflow_name and not cls.workflow_name.startswith(
            "sidecar-"
        ):
            return canonical
    return None


def resolve_effective_inner_workflow_spec(
    *,
    workflow_cls: type[BaseWorkflow],
    workflow_obj: BaseWorkflow,
    workflow_name: str,
    role_schemas: Mapping[str, Mapping[str, Any]],
    task_text: str,
    reference_workflow_specs: tuple[str, ...],
    explicit_inner_spec: str | Path | None,
) -> str | None:
    """Resolve the coupled inner workflow spec via `BaseWorkflow` hook or meta-supervision signature."""
    if explicit_inner_spec is not None and str(explicit_inner_spec).strip():
        return is_loadable_inner_candidate(
            str(explicit_inner_spec), outer_workflow_name=workflow_name
        )

    hook_fn = getattr(workflow_cls.resolve_coupled_inner_workflow_spec, "__func__", None)
    base_fn = getattr(BaseWorkflow.resolve_coupled_inner_workflow_spec, "__func__", None)
    if hook_fn is not None and hook_fn is not base_fn:
        resolved = workflow_cls.resolve_coupled_inner_workflow_spec(
            task_text=task_text,
            reference_workflow_specs=reference_workflow_specs,
        )
        if not resolved:
            return None
        return is_loadable_inner_candidate(resolved, outer_workflow_name=workflow_name) or resolved

    # Fallback when subclass has not overridden `resolve_coupled_inner_workflow_spec` yet:
    # detect workflow-neutral outer meta-supervision traits (no own companion roles + inner monitor/tools).
    declared_companions = getattr(workflow_obj, "companion_role_names", frozenset())
    all_tools = {tool for tools_map in role_schemas.values() for tool in tools_map}
    is_meta_supervisor = not declared_companions and (
        hasattr(workflow_obj, "inner_monitor") or bool(all_tools & META_SUPERVISION_TOOL_MARKERS)
    )
    if not is_meta_supervisor:
        return None

    for ref_spec in reference_workflow_specs:
        if valid_ref := is_loadable_inner_candidate(ref_spec, outer_workflow_name=workflow_name):
            return valid_ref

    if task_text:
        for match in TASK_WORKFLOW_SPEC_RE.finditer(task_text):
            token = match.group(1)
            if token and (
                valid_task_spec := is_loadable_inner_candidate(
                    token, outer_workflow_name=workflow_name
                )
            ):
                return valid_task_spec
        for builtin_name in sorted(loader.discover_builtin_workflows()):
            if (
                builtin_name != workflow_name
                and not builtin_name.startswith("sidecar-")
                and builtin_name in task_text
            ):
                return builtin_name

    return is_loadable_inner_candidate("task-default", outer_workflow_name=workflow_name)


def instantiate_coupled_inner_verification(
    *,
    inner_spec: str,
    outer_workflow_name: str,
    outer_workflow_obj: BaseWorkflow,
    sandbox_root: Path,
    task_file: Path | None,
    reference_directories: Sequence[Path],
    skills: Sequence[str] = (),
    has_explicit_references: bool,
    fallback_on_reference_error: bool = False,
) -> tuple[LoadedWorkflowVerification | None, list[str]]:
    """Instantiate and verify `inner_spec` + its companion sidecars inside `<sandbox>/coupled_inner/`."""
    warnings: list[str] = []
    candidates: list[str] = [inner_spec]
    fallback_default = WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK
    if fallback_on_reference_error and inner_spec != fallback_default:
        candidates.append(fallback_default)

    for idx, spec_candidate in enumerate(candidates):
        try:
            canonical_inner = loader.canonicalize_workflow_spec(spec_candidate)
            inner_cls = loader.load_workflow_class(canonical_inner)
            if inner_cls.workflow_name == outer_workflow_name:
                return None, warnings
            coupled_sandbox = (sandbox_root / "coupled_inner").resolve()
            coupled_sandbox.mkdir(parents=True, exist_ok=True)
            verification = verify_loaded_workflow(
                inner_cls,
                canonical_inner,
                inner_cls.workflow_name,
                coupled_sandbox,
                task_file=task_file,
                reference_directories=reference_directories,
                skills=skills,
                allow_inner_coupling=False,
                layer_prefix="inner",
            )
        except Exception as exc:
            if idx == 0 and len(candidates) > 1:
                warnings.append(
                    f"[coupled-inner::fallback] Could not instantiate `{spec_candidate}` "
                    f"({type(exc).__name__}: {exc}); falling back to `{fallback_default}`."
                )
                continue
            warnings.append(
                f"[coupled-inner::error] Could not instantiate `{spec_candidate}` "
                f"({type(exc).__name__}: {exc})."
            )
            return None, warnings

        inner_dir = verification.session_directory
        inner_rt = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME
        inner_rt.mkdir(parents=True, exist_ok=True)
        if not (inner_rt / WorkflowConfig.SESSION_RECORD_NAME).is_file():
            (inner_rt / WorkflowConfig.SESSION_RECORD_NAME).write_text(
                json.dumps(
                    {
                        "session_name": inner_dir.name,
                        "workflow_name": inner_cls.workflow_name,
                        "workflow_spec": canonical_inner,
                        "state": "running",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        register_fn = getattr(outer_workflow_obj, "register_managed_inner_session", None)
        if callable(register_fn):
            with suppress(OSError, ValueError, RuntimeError):
                register_fn(str(inner_dir), make_active=True)
        _ = has_explicit_references
        return verification, warnings
    return None, warnings


# ------------------------------------------------------------------
# Package resolution, sandbox runner bootstrap, and companion mounting
# ------------------------------------------------------------------


def resolve_workflow_package_dir(
    workflow_cls: type[BaseWorkflow],
    workflow_spec: str,
) -> Path | None:
    """Resolve the filesystem package directory owning `workflow_cls`, independent of `cwd`."""
    builtin_decl = loader.discover_builtin_workflows().get(workflow_spec)
    if builtin_decl is not None:
        return builtin_decl.package_dir.resolve()

    local_dir = loader.resolve_local_workflow_directory(workflow_spec)
    if local_dir is not None:
        return local_dir.resolve()

    declared_pkg = getattr(workflow_cls, "workflow_package_dir", None)
    if isinstance(declared_pkg, Path) and declared_pkg.is_dir():
        return declared_pkg.resolve()

    with suppress(OSError, TypeError):
        source_file = inspect.getsourcefile(workflow_cls)
        if source_file:
            return Path(source_file).resolve().parent
    return None


def instantiate_sandbox_workflow(
    *,
    workflow_cls: type[BaseWorkflow],
    workflow_name: str,
    task_path: Path,
    reference_names: tuple[str, ...],
    skills: tuple[str, ...] = (),
    outputs_dir: Path,
    cache_dir: Path,
) -> BaseWorkflow:
    """Instantiate `workflow_cls` inside `outputs_dir`, synthesizing a stub ref when required."""
    try:
        return WorkflowRunner(
            workflow_cls,
            WorkflowConfig(
                workflow_name=workflow_name,
                task=task_path,
                references=reference_names,
                skills=skills,
            ),
            f"check-{workflow_name}",
            outputs_dir,
            cache_dir=cache_dir,
        ).workflow
    except (ValueError, FileNotFoundError) as err:
        if reference_names or "reference" not in str(err).lower():
            raise
        synthetic_runtime = outputs_dir / "synthetic-ref" / "runtime"
        synthetic_runtime.mkdir(parents=True, exist_ok=True)
        (synthetic_runtime / "workflow.json").write_text(
            '{"session_name": "synthetic-ref", "workflow_name": "task-default", "state": "stopped"}\n',
            encoding="utf-8",
        )
        return WorkflowRunner(
            workflow_cls,
            WorkflowConfig(
                workflow_name=workflow_name,
                task=task_path,
                references=("synthetic-ref",),
                skills=skills,
            ),
            f"check-{workflow_name}",
            outputs_dir,
            cache_dir=cache_dir,
        ).workflow


def mount_companion_sidecars(
    *,
    workflow_obj: BaseWorkflow,
    workflow_name: str,
    task_path: Path,
    prompts_dirs: tuple[Path, ...],
    sandbox_root: Path,
    cache_dir: Path,
    probe_agent_config: AgentConfig,
    role_schemas: dict[str, dict[str, dict[str, Any]]],
) -> tuple[tuple[CompanionSidecarSpec, ...], list[str], list[str]]:
    """Instantiate companion supervisory sidecars declared in `workflow_obj.companion_role_names`."""
    declared_roles = getattr(workflow_obj, "companion_role_names", frozenset())
    if not declared_roles:
        return (), [], []

    mounted: list[CompanionSidecarSpec] = []
    violations: list[str] = []
    advisories: list[str] = []

    for role_name in ("Checker", "Watchdog", *sorted(str(r) for r in declared_roles)):
        if role_name not in declared_roles or role_name in role_schemas:
            continue
        sidecar_name = COMPANION_SIDECAR_MAP.get(role_name)
        if sidecar_name is None:
            continue
        with suppress(Exception):
            sidecar_cls = loader.load_workflow_class(sidecar_name)
            sidecar_pkg_dir = resolve_workflow_package_dir(sidecar_cls, sidecar_name)
            sidecar_dir = (sandbox_root / "subworkflows" / sidecar_name).resolve()
            sidecar_dir.mkdir(parents=True, exist_ok=True)
            sidecar_obj = sidecar_cls(
                WorkflowConfig(workflow_name=sidecar_name, task=task_path),
                sidecar_dir,
                cache_directory=cache_dir,
            )
            dynamic_sidecar = cast(Any, sidecar_obj)
            if hasattr(sidecar_obj, "attached_parent"):
                dynamic_sidecar.attached_parent = workflow_obj
            if hasattr(sidecar_obj, "parent_prompts_dirs"):
                dynamic_sidecar.parent_prompts_dirs = prompts_dirs

            lead_cls = getattr(sidecar_obj, "lead_role_cls", None)
            if lead_cls is None:
                lead_cls = next(
                    (
                        cls
                        for name, cls in sidecar_obj.agent_roles.items()
                        if name == role_name or name != "Coordinator"
                    ),
                    None,
                )
            if lead_cls is None:
                continue

            workgroup_name = getattr(sidecar_obj, "lead_workgroup_name", f"{role_name.lower()}s")
            workgroup = sidecar_obj.workgroups.ensure(str(workgroup_name))
            instance = lead_cls(
                f"{role_name.lower()}-1",
                workgroup,
                probe_agent_config,
                workflow=sidecar_obj,
            )
            refresh_fn = getattr(instance, "refresh_system_prompt", None)
            if callable(refresh_fn):
                refresh_fn()

            schemas, schema_issues = extract_and_lint_mcp_schemas(
                f"{workflow_name}[{sidecar_name}]",
                role_name,
                instance,
            )
            violations.extend(schema_issues)
            role_schemas[role_name] = schemas

            continuity_kind, _, _ = infer_role_continuity_policy(
                workflow_obj=sidecar_obj,
                package_dir=sidecar_pkg_dir,
                role_name=role_name,
                agent_instance=instance,
                role_tools=set(schemas),
            )

            class_prefix = lead_cls.__name__.removesuffix("Agent").lower()
            prefixes = tuple(dict.fromkeys((role_name.lower(), class_prefix)))
            sidecar_prompts_dirs = tuple(
                dict.fromkeys(
                    (
                        *prompts_dirs,
                        *(Path(p).resolve() for p in sidecar_obj.prompts_dirs),
                    )
                )
            )
            only_sidecar_dirs = tuple(Path(p).resolve() for p in sidecar_obj.prompts_dirs)
            prefix_tool_map = {prefix: schemas for prefix in prefixes}
            tpl_count, br_count, ast_v, ast_a = verify_workflow_templates_ast(
                sidecar_name,
                only_sidecar_dirs,
                prefix_tool_map,
                include_prefixes=frozenset(prefixes),
                extra_search_dirs=prompts_dirs,
            )
            violations.extend(ast_v)
            advisories.extend(ast_a)

            graph_summary = summarize_companion_turn_gates(
                lead_cls=lead_cls,
                role_name=role_name,
                sidecar_name=sidecar_name,
                only_sidecar_dirs=only_sidecar_dirs,
                prefixes=prefixes,
                continuity_kind=continuity_kind,
            )
            mounted.append(
                CompanionSidecarSpec(
                    role_name=role_name,
                    sidecar_name=sidecar_name,
                    sidecar_obj=sidecar_obj,
                    agent_instance=instance,
                    prompts_dirs=sidecar_prompts_dirs,
                    prompt_prefixes=prefixes,
                    templates_checked=tpl_count,
                    branches_checked=br_count,
                    graph_summary=graph_summary,
                    package_dir=sidecar_pkg_dir,
                )
            )
    return tuple(mounted), violations, advisories
