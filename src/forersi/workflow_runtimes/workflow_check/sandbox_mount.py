# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sandbox assembly, `< 12 KB` `INDEX.md` builder, and `0o500`/`0o400` read-only source mounting."""

from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from forersi.config import AgentConfig, WorkflowConfig
from forersi.workflow_runtimes import loader
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow, ReferenceSession
from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.state_graph import discover_workflow_state_graphs
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .cross_sections import (
    CompanionSidecarSpec,
    build_prompt_growth_markdown,
    clear_cross_section_caches,
    collect_check_context_documents,
    profile_continuous_window_growth,
    render_call_site_cross_sections,
    snapshot_reference_reality_in_sandbox,
)
from .models import (
    CapacityBoundaryProfile,
    LatchClosureFinding,
    LifecycleEntrypoint,
    ReferenceRealitySnapshot,
    RoleLifecycleSummary,
    StateGraphSummary,
    WakeupSubscriptionFact,
    WorkflowCheckBundle,
)
from .static_contracts import (
    WorkflowIntrospectionUnit,
    analyze_async_blocking_chains,
    analyze_state_latches,
    clear_static_contract_caches,
    cluster_lifecycle_entrypoints,
    collect_first_party_import_closure,
    extract_and_lint_mcp_schemas,
    extract_lifecycle_and_wakeups,
    extract_prompt_call_site_bindings,
    format_display_path,
    get_cached_prompt_environment,
    infer_role_continuity_policy,
    match_role_for_graph,
    probe_capacity_functions,
    summarize_companion_turn_gates,
    summarize_state_graph,
    verify_call_site_template_variables,
    verify_state_graph,
    verify_workflow_templates_ast,
)

__all__ = [
    "build_navigation_index_markdown",
    "lock_readonly_sandbox_tree",
    "readonly_source_sandbox",
    "unlock_readonly_sandbox_tree",
    "verify_all_builtin_workflows",
    "verify_workflow_contracts",
]

_MAX_INDEX_BYTES = 12_000
_SKIP_MOUNT_NAMES: frozenset[str] = frozenset(
    {"__pycache__", ".pytest_cache", ".ruff_cache", ".git", ".DS_Store"}
)
_META_SUPERVISION_TOOL_MARKERS: frozenset[str] = frozenset(
    {"attach_inner_session", "replace_inner_watchdog", "switch_inner_workflow"}
)
_TASK_WORKFLOW_SPEC_RE = re.compile(
    r"(?:--workflow\s+|inner[ _-]workflow\s*[:=]\s*`?|`)"
    r"(task-[a-z0-9_-]+|[A-Za-z0-9_./-]+/workflow\.py|[A-Za-z0-9_./-]+)",
    re.IGNORECASE,
)
_HYGIENE_CACHE: dict[tuple[Path, int], tuple[str, ...]] = {}


@dataclass(frozen=True, slots=True)
class _LoadedVerification:
    bundle: WorkflowCheckBundle
    session_directory: Path
    units: tuple[WorkflowIntrospectionUnit, ...]


def verify_workflow_contracts(
    workflow_spec: str | Path,
    *,
    task_file: Path | None = None,
    task_text: str | None = None,
    task_path: Path | None = None,
    reference_directories: Sequence[Path] = (),
    reference_dir: Path | None = None,
    skills: Sequence[str] = (),
    knowledge: Sequence[str] = (),
    inner_workflow_spec: str | Path | None = None,
) -> WorkflowCheckBundle:
    """Verify any ForeRSI workflow package inside an isolated temporary sandbox (0 LLM tokens)."""
    canonical_spec = loader.canonicalize_workflow_spec(str(workflow_spec).strip())
    effective_task = task_file if task_file is not None else task_path
    effective_refs: tuple[Path, ...] = (
        tuple(reference_directories)
        if reference_directories
        else ((reference_dir,) if reference_dir is not None else ())
    )
    prior_no_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        workflow_cls = loader.load_workflow_class(canonical_spec)
        with tempfile.TemporaryDirectory(prefix="frsi-wf-check-") as sandbox:
            return _verify_loaded_workflow(
                workflow_cls,
                workflow_spec=canonical_spec,
                workflow_name=workflow_cls.workflow_name,
                sandbox_root=Path(sandbox).resolve(),
                task_file=effective_task,
                inline_task_text=task_text,
                reference_directories=effective_refs,
                skills=skills,
                knowledge=knowledge,
                inner_workflow_spec=inner_workflow_spec,
                allow_inner_coupling=True,
            ).bundle
    finally:
        clear_static_contract_caches()
        clear_cross_section_caches()
        sys.dont_write_bytecode = prior_no_bytecode


def verify_all_builtin_workflows() -> dict[str, WorkflowCheckBundle]:
    """Verify every built-in workflow discovered under `src/forersi/workflows/`."""
    results: dict[str, WorkflowCheckBundle] = {}
    prior_no_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        with tempfile.TemporaryDirectory(prefix="frsi-builtin-check-") as sandbox:
            sandbox_root = Path(sandbox).resolve()
            for wf_name in sorted(loader.discover_builtin_workflows()):
                wf_sandbox = sandbox_root / wf_name
                wf_sandbox.mkdir(parents=True, exist_ok=True)
                wf_cls = loader.load_workflow_class(wf_name)
                results[wf_name] = _verify_loaded_workflow(
                    wf_cls,
                    workflow_spec=wf_name,
                    workflow_name=wf_name,
                    sandbox_root=wf_sandbox,
                    allow_inner_coupling=True,
                ).bundle
    finally:
        clear_static_contract_caches()
        clear_cross_section_caches()
        sys.dont_write_bytecode = prior_no_bytecode
    return results


@contextmanager
def readonly_source_sandbox(bundle: WorkflowCheckBundle) -> Generator[tuple[Path, Path]]:
    """Materialize `(agent_workdir, readonly_mount_dir)` locked at `0o500`/`0o400` and clean up."""
    base_tmp = Path(tempfile.mkdtemp(prefix="frsi-check-ro-")).resolve()
    agent_workdir = base_tmp / "agent_workdir"
    mount_dir = base_tmp / "readonly_mount"
    agent_workdir.mkdir(parents=True, exist_ok=True)
    mount_dir.mkdir(parents=True, exist_ok=True)
    try:
        _populate_readonly_mount(mount_dir, bundle)
        lock_readonly_sandbox_tree(mount_dir)
        yield agent_workdir, mount_dir
    finally:
        unlock_readonly_sandbox_tree(base_tmp)
        shutil.rmtree(base_tmp, onexc=_on_rmtree_readonly_error)


def lock_readonly_sandbox_tree(root: Path) -> None:
    """Recursively lock `root` to read-only permissions (`0o500` dirs, `0o400` files)."""
    if not root.exists():
        return
    for dirpath, _, filenames in os.walk(root, topdown=False):
        dp = Path(dirpath)
        for fname in filenames:
            fp = dp / fname
            if not fp.is_symlink():
                with suppress(OSError):
                    os.chmod(fp, stat.S_IRUSR)
        if not dp.is_symlink():
            with suppress(OSError):
                os.chmod(dp, stat.S_IRUSR | stat.S_IXUSR)


def unlock_readonly_sandbox_tree(root: Path) -> None:
    """Restore owner `rwx` / `rw` permissions across `root` prior to deletion."""
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dp = Path(dirpath)
        with suppress(OSError):
            os.chmod(dp, stat.S_IRWXU)
        for dname in dirnames:
            sub = dp / dname
            if not sub.is_symlink():
                with suppress(OSError):
                    os.chmod(sub, stat.S_IRWXU)
        for fname in filenames:
            fp = dp / fname
            if not fp.is_symlink():
                with suppress(OSError):
                    os.chmod(fp, stat.S_IRUSR | stat.S_IWUSR)


def _on_rmtree_readonly_error(func: Callable[..., Any], path_str: str, _exc: BaseException) -> None:
    p = Path(path_str)
    with suppress(OSError):
        os.chmod(p.parent, stat.S_IRWXU)
    with suppress(OSError):
        os.chmod(p, stat.S_IRWXU)
    with suppress(OSError):
        func(path_str)


def build_navigation_index_markdown(
    *,
    workflow_name: str,
    workflow_spec: str,
    entrypoints: Sequence[LifecycleEntrypoint],
    capacity_profiles: Sequence[CapacityBoundaryProfile],
    latch_findings: Sequence[LatchClosureFinding],
    role_lifecycles: Sequence[RoleLifecycleSummary],
    wakeup_subscriptions: Sequence[WakeupSubscriptionFact],
    companion_sidecars: Sequence[str],
    coupled_inner_name: str | None,
    reference_snapshot: ReferenceRealitySnapshot | None,
    advisories: Sequence[str],
) -> str:
    """Build `< 12 KB` factual navigation map (`INDEX.md`) pointing to mounted source line numbers."""
    lines: list[str] = [
        f"# Mounted Workflow Navigation Index: `{workflow_name}` (`{workflow_spec}`)",
        "",
        "- Mounted source layout: `workflow/` (target package), `inherited/` (MRO base workflows & principles), "
        "`runtime_deps/` (direct runtime modules), `sidecars/` (companion sidecars), "
        "`coupled_inner/` (when outer supervises inner), `cross_sections/` (100% unfolded prompts + "
        "`prompt_growth.md`), and `context/` (`--task` / `--reference` files). Use `grep -n` to confirm "
        "exact line numbers before citing `path:line`.",
    ]
    if companion_sidecars:
        lines.append(f"- Companion sidecars: {', '.join(f'`{s}`' for s in companion_sidecars)}")
    if coupled_inner_name:
        lines.append(f"- Coupled inner workflow: `{coupled_inner_name}` (`coupled_inner/`)")

    if reference_snapshot is not None:
        lines.extend(("", "## Reference Session Reality Snapshot (Read-Only Sandbox Copy)", ""))
        lines.append(reference_snapshot.format_markdown_block())

    lines.extend(("", "## 5-Stage Lifecycle Python Entrypoints", ""))
    if not entrypoints:
        lines.append("- Inspect `workflow/workflow.py:1` directly.")
    else:
        for ep in entrypoints[:22]:
            lines.append(
                f"- `{ep.stage}` | `{ep.qualname}` -> `{ep.mounted_location}` — {ep.summary}"
            )

    if capacity_profiles:
        lines.extend(
            (
                "",
                "## Slot-Capacity Boundary Valuation Table",
                "",
                "| Function | Scenario | Active Slots | Status | Inputs |",
                "| :--- | :--- | ---: | :--- | :--- |",
            )
        )
        for cap in capacity_profiles[:6]:
            for r in cap.rows:
                lines.append(
                    f"| `{cap.function_name}` (`{cap.source_location}`) | `{r.scenario}` | "
                    f"`{r.active_slots}` | `{r.finding_kind}` | `{r.inputs_repr}` |"
                )

    if latch_findings:
        lines.extend(
            (
                "",
                "## State-Latch Read/Write Closure Matrix",
                "",
                "| Latch | Status | Reads | Writes | Detail |",
                "| :--- | :--- | ---: | ---: | :--- |",
            )
        )
        for lf in latch_findings[:18]:
            lines.append(
                f"| `{lf.owner_name}.{lf.field_name}` | `{lf.status}` | "
                f"{len(lf.read_locations)} | {len(lf.write_locations)} | {lf.detail[:110]} |"
            )

    if role_lifecycles:
        lines.extend(
            (
                "",
                "## Role Conversation Continuity & Wakeup Matrix",
                "",
                "| Controller | Continuity | Driver | Wakeup Triggers |",
                "| :--- | :--- | :--- | :--- |",
            )
        )
        wakes_by_ctrl: dict[str, list[str]] = {}
        for w in wakeup_subscriptions:
            wakes_by_ctrl.setdefault(w.controller_id, []).append(
                f"`{w.signal_family}` @ `{w.source_location}`"
            )
        for lc in role_lifecycles[:14]:
            w_str = ", ".join(wakes_by_ctrl.get(lc.controller_id, ())[:3]) or "turn_loop"
            lines.append(
                f"| `{lc.controller_id}` | `{lc.continuity_kind}` | `{lc.concurrency_driver}` | {w_str} |"
            )

    if advisories:
        lines.extend(("", "## Layer-1 Static Advisories to Verify in Source", ""))
        for adv in advisories[:10]:
            lines.append(f"- {adv}")

    raw_md = "\n".join(lines) + "\n"
    encoded = raw_md.encode("utf-8")
    if len(encoded) <= _MAX_INDEX_BYTES:
        return raw_md
    clipped = encoded[: _MAX_INDEX_BYTES - 120].decode("utf-8", errors="ignore").rsplit("\n", 1)[0]
    return (
        f"{clipped}\n\n- (Index capped at < 12 KB; inspect mounted source directories directly.)\n"
    )


# ---------------------------------------------------------------------------
# Sandbox Workflow Instantiation & Layer-1 Verification Pipeline
# ---------------------------------------------------------------------------


def _verify_loaded_workflow(
    workflow_cls: type[BaseWorkflow],
    *,
    workflow_spec: str,
    workflow_name: str,
    sandbox_root: Path,
    task_file: Path | None = None,
    inline_task_text: str | None = None,
    reference_directories: Sequence[Path] = (),
    skills: Sequence[str] = (),
    knowledge: Sequence[str] = (),
    inner_workflow_spec: str | Path | None = None,
    allow_inner_coupling: bool = True,
    layer_prefix: str = "primary",
) -> _LoadedVerification:
    outputs_dir = sandbox_root / "outputs"
    cache_dir = sandbox_root / "cache"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    reference_names: list[str] = []
    reference_workflow_specs: list[str] = []
    resolved_ref_sessions: list[ReferenceSession] = []
    valid_ref_dirs: list[Path] = []
    for idx, ref_dir in enumerate(reference_directories, start=1):
        resolved_ref = ref_dir.expanduser().resolve()
        if not resolved_ref.is_dir():
            continue
        valid_ref_dirs.append(resolved_ref)
        recorded = _read_recorded_session_workflow_spec(resolved_ref)
        if recorded:
            reference_workflow_specs.append(recorded)
        stub_name = f"ref-{idx}"
        stub_dir = (outputs_dir / stub_name).resolve()
        stub_rt = stub_dir / "runtime"
        stub_rt.mkdir(parents=True, exist_ok=True)
        (stub_rt / "workflow.json").write_text(
            json.dumps(
                {
                    "session_name": stub_name,
                    "workflow_name": recorded or "task-default",
                    "workflow_spec": recorded or "task-default",
                    "state": "stopped",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        reference_names.append(stub_name)
        resolved_ref_sessions.append(ReferenceSession(name=resolved_ref.name, directory=stub_dir))

    user_task_path: Path | None = None
    task_text = inline_task_text or ""
    if task_file is not None and task_file.expanduser().is_file():
        user_task_path = task_file.expanduser().resolve()
        if not task_text:
            task_text = user_task_path.read_text(encoding="utf-8", errors="replace")
        sandbox_task_path = user_task_path
    else:
        sandbox_task_path = sandbox_root / "task.md"
        sandbox_task_path.write_text(
            task_text or "# Check Task\n\nVerify workflow contracts.\n",
            encoding="utf-8",
        )

    violations: list[str] = []
    advisories: list[str] = []
    package_dir = _resolve_workflow_package_dir(workflow_cls, workflow_spec)

    if package_dir is not None and package_dir.is_dir():
        h_key = (package_dir, package_dir.stat().st_mtime_ns)
        cached_h = _HYGIENE_CACHE.get(h_key)
        if cached_h is None:
            cached_h = tuple(
                check_workflow_hygiene(package_dir, knowledge_source="builtin").violations
            )
            _HYGIENE_CACHE[h_key] = cached_h
        violations.extend(f"[{workflow_name}::hygiene] {item}" for item in cached_h)

    ref_snapshot: ReferenceRealitySnapshot | None = None
    if layer_prefix != "inner" and valid_ref_dirs:
        ref_snapshot, ref_v, ref_a = snapshot_reference_reality_in_sandbox(
            valid_ref_dirs[0], sandbox_root / "ref_snapshots"
        )
        violations.extend(ref_v)
        advisories.extend(ref_a)

    workflow_obj = _instantiate_sandbox_workflow(
        workflow_cls=workflow_cls,
        workflow_name=workflow_name,
        task_path=sandbox_task_path,
        reference_names=tuple(reference_names),
        skills=tuple(skills),
        knowledge=tuple(knowledge),
        outputs_dir=outputs_dir,
        cache_dir=cache_dir,
    )
    if resolved_ref_sessions:
        workflow_obj.bind_reference_sessions(tuple(resolved_ref_sessions))

    inherited_dirs = _collect_inherited_package_dirs(workflow_obj, package_dir)
    runtime_deps = collect_first_party_import_closure(workflow_obj, package_dir, max_hops=1)

    probe_agent_cfg = AgentConfig(harness="pi", model="gpt-5.4")
    role_instances: dict[str, BaseAgent] = {}
    role_schemas: dict[str, dict[str, dict[str, Any]]] = {}
    own_role_schemas: dict[str, dict[str, dict[str, Any]]] = {}
    role_prefixes: dict[str, tuple[str, ...]] = {}

    for role_name, role_cls in workflow_obj.agent_roles.items():
        if role_name == "Coordinator":
            workgroup = workflow_obj.workgroups.global_workgroup
        else:
            lead_cls = getattr(workflow_obj, "lead_role_cls", None)
            lead_wg = getattr(workflow_obj, "lead_workgroup_name", None)
            if lead_cls is not None and role_cls is lead_cls and lead_wg:
                wg_name = str(lead_wg)
            elif role_name == "Knowledge":
                wg_name = "knowledge"
            else:
                wg_name = f"{role_name.lower()}s"
            workgroup = workflow_obj.workgroups.ensure(wg_name)
        try:
            inst = role_cls(
                f"{role_name.lower()}-1",
                workgroup,
                probe_agent_cfg,
                workflow=workflow_obj,
            )
        except Exception as exc:
            violations.append(
                f"[{workflow_name}::{role_name}] Failed to instantiate `{role_cls.__name__}`: {exc}"
            )
            continue
        role_instances[role_name] = inst
        schemas, s_issues = extract_and_lint_mcp_schemas(workflow_name, role_name, inst)
        violations.extend(s_issues)
        role_schemas[role_name] = schemas
        own_role_schemas[role_name] = schemas
        cls_pfx = role_cls.__name__.removesuffix("Agent").lower()
        role_prefixes[role_name] = tuple(dict.fromkeys((role_name.lower(), cls_pfx)))

    active_prompts_fn = getattr(workflow_obj, "active_prompts_dirs", None)
    raw_prompt_dirs = (
        active_prompts_fn() if callable(active_prompts_fn) else workflow_obj.prompts_dirs
    )
    prompts_dirs = tuple(Path(p).resolve() for p in raw_prompt_dirs if Path(p).is_dir())
    uses_resident_coord = bool(
        getattr(workflow_cls, "uses_resident_coordinator", False)
        and getattr(workflow_obj, "attached_parent", None) is None
    )

    prompt_env = get_cached_prompt_environment(prompts_dirs)
    raw_graphs = discover_workflow_state_graphs(
        workflow_cls, package_dir, workflow_obj=workflow_obj
    )
    graph_summaries: list[StateGraphSummary] = []
    roles_with_explicit_graphs: set[str] = set()
    for graph in raw_graphs:
        matched_role, matched_tools = match_role_for_graph(graph, role_schemas)
        if (
            matched_role == "Coordinator" or graph.name.lower().startswith("coordinator/")
        ) and not uses_resident_coord:
            continue
        if matched_tools is not None:
            violations.extend(verify_state_graph(graph, matched_tools, prompt_env=prompt_env))
        roles_with_explicit_graphs.add(matched_role)
        graph_summaries.append(summarize_state_graph(graph, matched_role, workflow_name))

    for role_name, inst in role_instances.items():
        if role_name == "Coordinator" or role_name in roles_with_explicit_graphs:
            continue
        r_schemas = own_role_schemas.get(role_name, {})
        cont_kind, _, _ = infer_role_continuity_policy(
            workflow_obj=workflow_obj,
            package_dir=package_dir,
            role_name=role_name,
            agent_instance=inst,
            role_tools=set(r_schemas),
        )
        pfxs = role_prefixes.get(role_name, (role_name.lower(),))
        synthesized_gate_graph = summarize_companion_turn_gates(
            lead_cls=type(inst),
            role_name=role_name,
            sidecar_name=workflow_name,
            only_sidecar_dirs=prompts_dirs,
            prefixes=pfxs,
            continuity_kind=cont_kind,
            is_companion=False,
            registered_step_tools=tuple(inst.registered_step_models.values()),
        )
        if synthesized_gate_graph is not None:
            graph_summaries.append(synthesized_gate_graph)

    companion_specs, comp_v, comp_a = _mount_companion_sidecars(
        workflow_obj=workflow_obj,
        workflow_name=workflow_name,
        task_path=sandbox_task_path,
        prompts_dirs=prompts_dirs,
        sandbox_root=sandbox_root,
        cache_dir=cache_dir,
        probe_agent_config=probe_agent_cfg,
        role_schemas=role_schemas,
    )
    violations.extend(comp_v)
    advisories.extend(comp_a)
    companion_names = tuple(c.sidecar_name for c in companion_specs)
    companion_pkg_dirs = {
        c.sidecar_name: c.package_dir for c in companion_specs if c.package_dir is not None
    }
    own_prefixes = {pfx for pfxs in role_prefixes.values() for pfx in pfxs}
    companion_only_prefixes = {
        pfx for c in companion_specs for pfx in c.prompt_prefixes if pfx not in own_prefixes
    }

    prefix_tool_map: dict[str, Mapping[str, Mapping[str, Any]]] = {}
    for r_name, pfxs in role_prefixes.items():
        for pfx in pfxs:
            prefix_tool_map[pfx] = role_schemas.get(r_name, {})
    for comp in companion_specs:
        for pfx in comp.prompt_prefixes:
            prefix_tool_map.setdefault(pfx, role_schemas.get(comp.role_name, {}))
    primary_include_prefixes: frozenset[str] | None = None
    if companion_only_prefixes:
        discovered_primary_prefixes = {
            j2_path.relative_to(root).parts[0]
            for root in prompts_dirs
            for j2_path in root.rglob("*.j2")
            if len(j2_path.relative_to(root).parts) > 1
        }
        primary_include_prefixes = frozenset(discovered_primary_prefixes - companion_only_prefixes)
    tpl_checked, br_checked, ast_v, ast_a = verify_workflow_templates_ast(
        workflow_name,
        prompts_dirs,
        prefix_tool_map,
        include_prefixes=primary_include_prefixes,
        uses_resident_coordinator=uses_resident_coord,
    )
    violations.extend(ast_v)
    advisories.extend(ast_a)

    for comp in companion_specs:
        tpl_checked += comp.templates_checked
        br_checked += comp.branches_checked
        if comp.graph_summary is not None:
            graph_summaries.append(comp.graph_summary)

    coupled_verif: _LoadedVerification | None = None
    if allow_inner_coupling:
        resolved_inner = _resolve_effective_inner_workflow_spec(
            workflow_cls=workflow_cls,
            workflow_obj=workflow_obj,
            workflow_name=workflow_name,
            role_schemas=role_schemas,
            task_text=task_text,
            reference_workflow_specs=tuple(reference_workflow_specs),
            explicit_inner_spec=inner_workflow_spec,
        )
        if resolved_inner is not None:
            coupled_verif, coupled_warn = _instantiate_coupled_inner_verification(
                inner_spec=resolved_inner,
                outer_workflow_name=workflow_name,
                outer_workflow_obj=workflow_obj,
                sandbox_root=sandbox_root,
                task_file=task_file,
                inline_task_text=inline_task_text,
                reference_directories=valid_ref_dirs,
                skills=(*skills, *(str(s.directory) for s in workflow_obj.session_skills)),
                knowledge=knowledge,
                fallback_on_reference_error=(inner_workflow_spec is None),
            )
            advisories.extend(coupled_warn)
            if coupled_verif is not None:
                violations.extend(
                    f"[coupled-inner::{v}]" if not v.startswith("[") else v
                    for v in coupled_verif.bundle.violations
                )

    own_units: list[WorkflowIntrospectionUnit] = [
        WorkflowIntrospectionUnit(
            scope_name=workflow_name,
            workflow_obj=workflow_obj,
            package_dir=package_dir,
            role_instances=role_instances,
            role_schemas=own_role_schemas,
            is_companion=False,
        ),
        *(
            WorkflowIntrospectionUnit(
                scope_name=f"{workflow_name}[{c.sidecar_name}]",
                workflow_obj=c.sidecar_obj,
                package_dir=c.package_dir,
                role_instances={c.role_name: c.agent_instance},
                role_schemas={c.role_name: role_schemas.get(c.role_name, {})},
                is_companion=True,
            )
            for c in companion_specs
        ),
    ]
    all_units = (
        (*own_units, *coupled_verif.units) if coupled_verif is not None else tuple(own_units)
    )
    lifecycles, wakeups = (
        extract_lifecycle_and_wakeups(all_units) if layer_prefix != "inner" else ((), ())
    )

    bindings = extract_prompt_call_site_bindings(
        workflow_obj=workflow_obj,
        package_dir=package_dir,
        state_graphs=graph_summaries,
        role_schemas=role_schemas,
        role_prefixes=role_prefixes,
        role_lifecycles=lifecycles,
    )
    injected_keys: set[str] = {
        "session_directory",
        "workspaces_directory",
        "shared_directory",
        "shared_docs",
        "shared_cache",
        "reference_sessions",
        "knowledge_store",
        "session_knowledge",
        "mounted_knowledge",
        "overview_report_path",
        "frontier_brief_path",
        "operator_intent_path",
    }
    for ctx_hook in ("active_prompt_context", "extra_prompt_context"):
        hook_fn = getattr(workflow_obj, ctx_hook, None)
        if callable(hook_fn):
            with suppress(Exception):
                raw_ctx = hook_fn()
                if isinstance(raw_ctx, Mapping):
                    injected_keys.update(str(k) for k in raw_ctx)

    var_v, var_a = verify_call_site_template_variables(
        workflow_name,
        prompts_dirs,
        bindings,
        workflow_injected_keys=frozenset(injected_keys),
    )
    violations.extend(var_v)
    advisories.extend(var_a)

    latches, latch_v = analyze_state_latches(
        workflow_name=workflow_name,
        workflow_obj=workflow_obj,
        package_dir=package_dir,
        runtime_dep_files=runtime_deps,
        call_site_bindings=bindings,
    )
    violations.extend(latch_v)

    cap_profiles = probe_capacity_functions(
        workflow_obj=workflow_obj,
        package_dir=package_dir,
        runtime_dep_files=runtime_deps,
    )
    for cp in cap_profiles:
        for r in cp.rows:
            if r.finding_kind in ("idle_starvation", "exceeds_configured_max"):
                violations.append(
                    f"[{workflow_name}::capacity::{cp.function_name}] ({cp.source_location}) "
                    f"{r.scenario}: {r.detail}"
                )
            elif r.finding_kind == "mid_run_peer_collapse":
                advisories.append(
                    f"[{workflow_name}::capacity::{cp.function_name}] ({cp.source_location}) "
                    f"{r.scenario}: {r.detail}"
                )

    async_chains, async_v, async_a = analyze_async_blocking_chains(
        workflow_name=workflow_name,
        workflow_obj=workflow_obj,
        package_dir=package_dir,
        runtime_dep_files=runtime_deps,
    )
    violations.extend(async_v)
    advisories.extend(async_a)

    sections, sec_v, sec_a = render_call_site_cross_sections(
        workflow_obj=workflow_obj,
        workflow_name=workflow_name,
        task_path=sandbox_task_path,
        prompts_dirs=prompts_dirs,
        role_instances=role_instances,
        role_schemas=role_schemas,
        role_prefixes=role_prefixes,
        state_graphs=graph_summaries,
        call_site_bindings=bindings,
        companion_specs=companion_specs,
        uses_resident_coordinator=uses_resident_coord,
    )
    violations.extend(sec_v)
    advisories.extend(sec_a)

    growth_profiles, gr_v, gr_a = profile_continuous_window_growth(
        workflow_obj=workflow_obj,
        workflow_name=workflow_name,
        task_path=sandbox_task_path,
        prompts_dirs=prompts_dirs,
        role_schemas=role_schemas,
        call_site_bindings=bindings,
        role_lifecycles=lifecycles,
    )
    violations.extend(gr_v)
    advisories.extend(gr_a)
    growth_md = build_prompt_growth_markdown(workflow_name, growth_profiles)

    def _mount_rel(py_path: Path) -> str:
        res = py_path.resolve()
        if package_dir is not None and res.is_relative_to(package_dir.resolve()):
            return f"workflow/{res.relative_to(package_dir.resolve()).as_posix()}"
        for inh in inherited_dirs:
            if res.is_relative_to(inh.resolve()):
                return f"inherited/{inh.name}/{res.relative_to(inh.resolve()).as_posix()}"
        return f"runtime_deps/{format_display_path(res)}"

    inner_name = coupled_verif.bundle.workflow_name if coupled_verif is not None else None
    entrypoints = cluster_lifecycle_entrypoints(
        workflow_obj=workflow_obj,
        package_dir=package_dir,
        mount_prefix_resolver=_mount_rel,
        coupled_inner_name=inner_name,
    )

    ctx_docs = ()
    if layer_prefix != "inner":
        doc_groups = [
            collect_check_context_documents(
                task_path=user_task_path,
                task_text=(task_text if (user_task_path or inline_task_text) else None),
                reference_dir=(valid_ref_dirs[0] if valid_ref_dirs else None),
            )
        ]
        for extra_ref in valid_ref_dirs[1:]:
            doc_groups.append(
                collect_check_context_documents(
                    task_path=None, task_text=None, reference_dir=extra_ref
                )
            )
        ctx_docs = tuple(d for grp in doc_groups for d in grp)

    dedup_v = tuple(dict.fromkeys(violations))
    dedup_a = tuple(dict.fromkeys(advisories))
    index_md = build_navigation_index_markdown(
        workflow_name=workflow_name,
        workflow_spec=workflow_spec,
        entrypoints=entrypoints,
        capacity_profiles=cap_profiles,
        latch_findings=latches,
        role_lifecycles=lifecycles,
        wakeup_subscriptions=wakeups,
        companion_sidecars=companion_names,
        coupled_inner_name=inner_name,
        reference_snapshot=ref_snapshot,
        advisories=dedup_a,
    )

    bundle = WorkflowCheckBundle(
        workflow_spec=workflow_spec,
        workflow_name=workflow_name,
        package_dir=package_dir,
        inherited_package_dirs=inherited_dirs,
        runtime_dep_files=runtime_deps,
        companion_workflows=companion_names,
        companion_package_dirs=companion_pkg_dirs,
        templates_checked=tpl_checked,
        branches_checked=br_checked,
        mcp_schemas=role_schemas,
        state_graphs=tuple(graph_summaries),
        call_site_bindings=bindings,
        window_byte_profiles=growth_profiles,
        latch_findings=latches,
        capacity_profiles=cap_profiles,
        async_blocking_chains=async_chains,
        lifecycle_entrypoints=entrypoints,
        cross_sections=sections,
        violations=dedup_v,
        advisories=dedup_a,
        coupled_inner_bundle=(coupled_verif.bundle if coupled_verif is not None else None),
        reference_snapshot=ref_snapshot,
        task_text=(task_text if (user_task_path or inline_task_text) else None),
        task_path=user_task_path,
        context_documents=ctx_docs,
        role_lifecycles=lifecycles,
        wakeup_subscriptions=wakeups,
        navigation_index_markdown=index_md,
        prompt_growth_markdown=growth_md,
    )
    return _LoadedVerification(bundle, workflow_obj.session_directory, tuple(all_units))


# ---------------------------------------------------------------------------
# Package Discovery, Sandbox Runner Bootstrap, Coupled Inner & Read-Only Mount
# ---------------------------------------------------------------------------


def _resolve_workflow_package_dir(
    workflow_cls: type[BaseWorkflow],
    workflow_spec: str,
) -> Path | None:
    builtin_decl = loader.discover_builtin_workflows().get(workflow_spec)
    if builtin_decl is not None:
        return builtin_decl.package_dir.resolve()
    local_dir = loader.resolve_local_workflow_directory(workflow_spec)
    if local_dir is not None:
        return local_dir.resolve()
    declared = getattr(workflow_cls, "workflow_package_dir", None)
    if isinstance(declared, Path) and declared.is_dir():
        return declared.resolve()
    with suppress(OSError, TypeError):
        src = inspect.getsourcefile(workflow_cls)
        if src:
            return Path(src).resolve().parent
    return None


def _collect_inherited_package_dirs(
    workflow_obj: BaseWorkflow,
    package_dir: Path | None,
) -> tuple[Path, ...]:
    dirs: list[Path] = []
    seen = {package_dir.resolve()} if package_dir is not None else set()
    for base_cls in inspect.getmro(type(workflow_obj)):
        if base_cls in (object, BaseWorkflow):
            continue
        mod_name = getattr(base_cls, "__module__", "")
        if mod_name.startswith("forersi.workflows."):
            with suppress(TypeError, OSError):
                src = inspect.getsourcefile(base_cls)
                if src:
                    parent = Path(src).resolve().parent
                    if parent not in seen and parent.is_dir():
                        seen.add(parent)
                        dirs.append(parent)
    principles_dir = Path(__file__).resolve().parents[2] / "workflows" / "principles"
    if principles_dir.is_dir() and principles_dir.resolve() not in seen:
        dirs.append(principles_dir.resolve())
    return tuple(dirs)


def _instantiate_sandbox_workflow(
    *,
    workflow_cls: type[BaseWorkflow],
    workflow_name: str,
    task_path: Path,
    reference_names: tuple[str, ...],
    skills: tuple[str, ...] = (),
    knowledge: tuple[str, ...] = (),
    outputs_dir: Path,
    cache_dir: Path,
) -> BaseWorkflow:
    try:
        return WorkflowRunner(
            workflow_cls,
            WorkflowConfig(
                workflow_name=workflow_name,
                task=task_path,
                references=reference_names,
                skills=skills,
                knowledge=knowledge,
            ),
            f"check-{workflow_name}",
            outputs_dir,
            cache_dir=cache_dir,
        ).workflow
    except ValueError as err:
        if reference_names or "--reference" not in str(err):
            raise
        syn_dir = outputs_dir / "synthetic-ref" / "runtime"
        syn_dir.mkdir(parents=True, exist_ok=True)
        (syn_dir / "workflow.json").write_text(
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
                knowledge=knowledge,
            ),
            f"check-{workflow_name}",
            outputs_dir,
            cache_dir=cache_dir,
        ).workflow


def _mount_companion_sidecars(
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
    declared_roles = getattr(workflow_obj, "companion_role_names", frozenset())
    if not declared_roles:
        return (), [], []

    mounted: list[CompanionSidecarSpec] = []
    violations: list[str] = []
    advisories: list[str] = []
    mounted_sidecar_names: set[str] = set()

    for role_name in ("Checker", "Watchdog", "Knowledge", *sorted(str(r) for r in declared_roles)):
        if role_name not in declared_roles or role_name in role_schemas:
            continue
        sidecar_name = loader.companion_sidecar_workflow_name(role_name)
        if sidecar_name is None or sidecar_name in mounted_sidecar_names:
            continue
        with suppress(Exception):
            sidecar_cls = loader.load_workflow_class(sidecar_name)
            sidecar_pkg_dir = _resolve_workflow_package_dir(sidecar_cls, sidecar_name)
            sidecar_dir = (sandbox_root / "subworkflows" / sidecar_name).resolve()
            sidecar_dir.mkdir(parents=True, exist_ok=True)
            sidecar_obj = sidecar_cls(
                WorkflowConfig(workflow_name=sidecar_name, task=task_path),
                sidecar_dir,
                cache_directory=cache_dir,
            )
            dyn = cast(Any, sidecar_obj)
            if hasattr(sidecar_obj, "attached_parent"):
                dyn.attached_parent = workflow_obj
            if hasattr(sidecar_obj, "parent_prompts_dirs"):
                dyn.parent_prompts_dirs = prompts_dirs

            candidate_roles: list[tuple[str, type[BaseAgent]]] = []
            lead_cls = getattr(sidecar_obj, "lead_role_cls", None)
            if role_name in sidecar_obj.agent_roles:
                candidate_roles.append((role_name, sidecar_obj.agent_roles[role_name]))
            elif lead_cls is not None:
                candidate_roles.append((role_name, lead_cls))
            for extra_role_name, extra_role_cls in sidecar_obj.agent_roles.items():
                if (
                    extra_role_name != "Coordinator"
                    and extra_role_name not in role_schemas
                    and all(existing != extra_role_name for existing, _ in candidate_roles)
                ):
                    candidate_roles.append((extra_role_name, extra_role_cls))
            if not candidate_roles:
                continue

            mounted_sidecar_names.add(sidecar_name)
            only_dirs = tuple(
                Path(p).resolve() for p in sidecar_obj.prompts_dirs if Path(p).is_dir()
            )
            combined_dirs = tuple(dict.fromkeys((*prompts_dirs, *only_dirs)))
            sc_graphs = discover_workflow_state_graphs(
                sidecar_cls, sidecar_pkg_dir, workflow_obj=sidecar_obj
            )
            sc_prompt_env = get_cached_prompt_environment(combined_dirs)

            for sc_role_name, sc_role_cls in candidate_roles:
                if sc_role_name in role_schemas:
                    continue
                lead_wg = getattr(sidecar_obj, "lead_workgroup_name", None)
                if lead_cls is not None and sc_role_cls is lead_cls and lead_wg:
                    wg_name = str(lead_wg)
                elif sc_role_name == "Knowledge":
                    wg_name = "knowledge"
                else:
                    wg_name = f"{sc_role_name.lower()}s"
                workgroup = sidecar_obj.workgroups.ensure(wg_name)
                inst = sc_role_cls(
                    f"{sc_role_name.lower()}-1",
                    workgroup,
                    probe_agent_config,
                    workflow=sidecar_obj,
                )
                refresh_fn = getattr(inst, "refresh_system_prompt", None)
                if callable(refresh_fn):
                    refresh_fn()

                schemas, s_issues = extract_and_lint_mcp_schemas(
                    f"{workflow_name}[{sidecar_name}]", sc_role_name, inst
                )
                violations.extend(s_issues)
                role_schemas[sc_role_name] = schemas

                cont_kind, _, _ = infer_role_continuity_policy(
                    workflow_obj=sidecar_obj,
                    package_dir=sidecar_pkg_dir,
                    role_name=sc_role_name,
                    agent_instance=inst,
                    role_tools=set(schemas),
                )
                cls_pfx = sc_role_cls.__name__.removesuffix("Agent").lower()
                pfxs = tuple(dict.fromkeys((sc_role_name.lower(), cls_pfx)))
                tpl_c, br_c, ast_v, ast_a = verify_workflow_templates_ast(
                    sidecar_name,
                    combined_dirs,
                    {p: schemas for p in pfxs},
                    include_prefixes=frozenset(pfxs),
                    uses_resident_coordinator=False,
                )
                violations.extend(ast_v)
                advisories.extend(ast_a)

                matched_graph = None
                for sc_g in sc_graphs:
                    m_role, _ = match_role_for_graph(sc_g, {sc_role_name: schemas})
                    if m_role == sc_role_name:
                        matched_graph = sc_g
                        break
                if matched_graph is not None:
                    violations.extend(
                        verify_state_graph(
                            matched_graph,
                            set(schemas),
                            prompt_env=sc_prompt_env,
                        )
                    )
                    base_sum = summarize_state_graph(matched_graph, sc_role_name, sidecar_name)
                    g_sum = StateGraphSummary(
                        graph_name=base_sum.graph_name,
                        role_name=base_sum.role_name,
                        reset_origins=base_sum.reset_origins,
                        steps=base_sum.steps,
                        source_workflow=sidecar_name,
                        is_companion=True,
                    )
                else:
                    g_sum = summarize_companion_turn_gates(
                        lead_cls=sc_role_cls,
                        role_name=sc_role_name,
                        sidecar_name=sidecar_name,
                        only_sidecar_dirs=only_dirs,
                        prefixes=pfxs,
                        continuity_kind=cont_kind,
                        is_companion=True,
                        registered_step_tools=tuple(inst.registered_step_models.values()),
                    )
                sc_bindings = extract_prompt_call_site_bindings(
                    workflow_obj=sidecar_obj,
                    package_dir=sidecar_pkg_dir,
                    state_graphs=(g_sum,) if g_sum is not None else (),
                    role_schemas={sc_role_name: schemas},
                    role_prefixes={sc_role_name: pfxs},
                )
                mounted.append(
                    CompanionSidecarSpec(
                        role_name=sc_role_name,
                        sidecar_name=sidecar_name,
                        sidecar_obj=sidecar_obj,
                        agent_instance=inst,
                        prompts_dirs=combined_dirs,
                        prompt_prefixes=pfxs,
                        templates_checked=tpl_c,
                        branches_checked=br_c,
                        graph_summary=g_sum,
                        package_dir=sidecar_pkg_dir,
                        call_site_bindings=sc_bindings,
                    )
                )
    return tuple(mounted), violations, advisories


def _read_recorded_session_workflow_spec(session_dir: Path) -> str | None:
    rt_dir = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
    active_wf = rt_dir / "active_workflow.json"
    if active_wf.is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(active_wf.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping) and payload.get("status") == "active":
                wf_dir = str(payload.get("workflow_dir") or "").strip()
                if wf_dir and Path(wf_dir).expanduser().is_dir():
                    return str(Path(wf_dir).expanduser().resolve())
                host_spec = str(payload.get("host_workflow_spec") or "").strip()
                if host_spec and host_spec != "generic":
                    return host_spec

    record_file = rt_dir / WorkflowConfig.SESSION_RECORD_NAME
    if record_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                for key in ("workflow_spec", "workflow_name"):
                    raw_val = str(payload.get(key) or "").strip()
                    if raw_val and raw_val != "generic":
                        return raw_val
    return None


def _is_loadable_inner_candidate(spec: str, *, outer_workflow_name: str) -> str | None:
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


def _resolve_effective_inner_workflow_spec(
    *,
    workflow_cls: type[BaseWorkflow],
    workflow_obj: BaseWorkflow,
    workflow_name: str,
    role_schemas: Mapping[str, Mapping[str, Any]],
    task_text: str,
    reference_workflow_specs: tuple[str, ...],
    explicit_inner_spec: str | Path | None,
) -> str | None:
    if explicit_inner_spec is not None and str(explicit_inner_spec).strip():
        return _is_loadable_inner_candidate(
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
        return _is_loadable_inner_candidate(resolved, outer_workflow_name=workflow_name) or resolved

    declared_companions = getattr(workflow_obj, "companion_role_names", frozenset())
    all_tools = {t for tools_map in role_schemas.values() for t in tools_map}
    is_meta = not declared_companions and (
        hasattr(workflow_obj, "inner_monitor") or bool(all_tools & _META_SUPERVISION_TOOL_MARKERS)
    )
    if not is_meta:
        return None

    for ref_spec in reference_workflow_specs:
        if valid := _is_loadable_inner_candidate(ref_spec, outer_workflow_name=workflow_name):
            return valid

    if task_text:
        for match in _TASK_WORKFLOW_SPEC_RE.finditer(task_text):
            tok = match.group(1)
            if tok and (
                valid := _is_loadable_inner_candidate(tok, outer_workflow_name=workflow_name)
            ):
                return valid
        for builtin_name in sorted(loader.discover_builtin_workflows()):
            if (
                builtin_name != workflow_name
                and not builtin_name.startswith("sidecar-")
                and builtin_name in task_text
            ):
                return builtin_name

    return _is_loadable_inner_candidate("task-default", outer_workflow_name=workflow_name)


def _instantiate_coupled_inner_verification(
    *,
    inner_spec: str,
    outer_workflow_name: str,
    outer_workflow_obj: BaseWorkflow,
    sandbox_root: Path,
    task_file: Path | None,
    inline_task_text: str | None,
    reference_directories: Sequence[Path],
    skills: Sequence[str],
    knowledge: Sequence[str] = (),
    fallback_on_reference_error: bool,
) -> tuple[_LoadedVerification | None, list[str]]:
    warnings: list[str] = []
    candidates = [inner_spec]
    fallback_default = WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK
    if fallback_on_reference_error and inner_spec != fallback_default:
        candidates.append(fallback_default)

    for idx, cand in enumerate(candidates):
        try:
            canonical_inner = loader.canonicalize_workflow_spec(cand)
            inner_cls = loader.load_workflow_class(canonical_inner)
            if inner_cls.workflow_name == outer_workflow_name:
                return None, warnings
            coupled_sandbox = (sandbox_root / "coupled_inner").resolve()
            coupled_sandbox.mkdir(parents=True, exist_ok=True)
            verif = _verify_loaded_workflow(
                inner_cls,
                workflow_spec=canonical_inner,
                workflow_name=inner_cls.workflow_name,
                sandbox_root=coupled_sandbox,
                task_file=task_file,
                inline_task_text=inline_task_text,
                reference_directories=reference_directories,
                skills=skills,
                knowledge=knowledge,
                allow_inner_coupling=False,
                layer_prefix="inner",
            )
        except Exception as exc:
            if idx == 0 and len(candidates) > 1:
                warnings.append(
                    f"[coupled-inner::fallback] Could not instantiate `{cand}` "
                    f"({type(exc).__name__}: {exc}); falling back to `{fallback_default}`."
                )
                continue
            warnings.append(
                f"[coupled-inner::error] Could not instantiate `{cand}` ({type(exc).__name__}: {exc})."
            )
            return None, warnings

        inner_dir = verif.session_directory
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
        reg_fn = getattr(outer_workflow_obj, "register_managed_inner_session", None)
        if callable(reg_fn):
            with suppress(OSError, ValueError, RuntimeError):
                reg_fn(str(inner_dir), make_active=True)
        return verif, warnings
    return None, warnings


def _populate_readonly_mount(mount_dir: Path, bundle: WorkflowCheckBundle) -> None:
    """Populate `readonly_mount/` with real source trees, unfolded cross-sections, and `INDEX.md`."""
    (mount_dir / "INDEX.md").write_text(bundle.navigation_index_markdown, encoding="utf-8")

    if bundle.package_dir is not None and bundle.package_dir.is_dir():
        _copy_tree_filtered(bundle.package_dir, mount_dir / "workflow")

    for inh_dir in bundle.inherited_package_dirs:
        if inh_dir.is_dir():
            _copy_tree_filtered(inh_dir, mount_dir / "inherited" / inh_dir.name)

    for dep_py in bundle.runtime_dep_files:
        if dep_py.is_file():
            rel = format_display_path(dep_py)
            dst = mount_dir / "runtime_deps" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dep_py, dst)

    for sc_name, sc_dir in bundle.companion_package_dirs.items():
        if sc_dir.is_dir():
            _copy_tree_filtered(sc_dir, mount_dir / "sidecars" / sc_name)

    cs_root = mount_dir / "cross_sections"
    cs_root.mkdir(parents=True, exist_ok=True)
    (cs_root / "prompt_growth.md").write_text(bundle.prompt_growth_markdown, encoding="utf-8")
    for idx, sec in enumerate(bundle.cross_sections, start=1):
        safe_tpl = re.sub(r"[^A-Za-z0-9_.-]+", "_", sec.template_name.removesuffix(".j2"))
        safe_var = re.sub(r"[^A-Za-z0-9_.-]+", "_", sec.variant_label)
        fname = f"{idx:02d}_{sec.role_name.lower()}__{safe_tpl}__{safe_var}.md"
        hdr = (
            f"<!-- role={sec.role_name} template={sec.template_name} "
            f"variant={sec.variant_label} step={sec.step_name or 'none'} "
            f"call_site={sec.call_site_location or 'n/a'} "
            f"expected_tools={','.join(sec.expected_tools)} -->\n\n"
        )
        (cs_root / fname).write_text(f"{hdr}{sec.rendered_text}\n", encoding="utf-8")

    if bundle.coupled_inner_bundle is not None:
        inner = bundle.coupled_inner_bundle
        inner_root = mount_dir / "coupled_inner"
        inner_root.mkdir(parents=True, exist_ok=True)
        (inner_root / "INDEX.md").write_text(inner.navigation_index_markdown, encoding="utf-8")
        if inner.package_dir is not None and inner.package_dir.is_dir():
            _copy_tree_filtered(inner.package_dir, inner_root / "workflow")
        inner_cs = inner_root / "cross_sections"
        inner_cs.mkdir(parents=True, exist_ok=True)
        (inner_cs / "prompt_growth.md").write_text(inner.prompt_growth_markdown, encoding="utf-8")
        for idx, sec in enumerate(inner.cross_sections, start=1):
            safe_tpl = re.sub(r"[^A-Za-z0-9_.-]+", "_", sec.template_name.removesuffix(".j2"))
            fname = f"{idx:02d}_{sec.role_name.lower()}__{safe_tpl}.md"
            (inner_cs / fname).write_text(sec.rendered_text + "\n", encoding="utf-8")

    if bundle.context_documents:
        ctx_root = mount_dir / "context"
        ctx_root.mkdir(parents=True, exist_ok=True)
        for idx, doc in enumerate(bundle.context_documents, start=1):
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", doc.title)
            ext = doc.path.suffix if doc.path.suffix else ".md"
            if not safe_name.endswith(ext):
                safe_name = f"{safe_name}{ext}"
            (ctx_root / f"{idx:02d}_{safe_name}").write_text(doc.content, encoding="utf-8")
        if bundle.reference_snapshot is not None:
            (ctx_root / "reference_snapshot.json").write_text(
                json.dumps(
                    {
                        "reference_dir": str(bundle.reference_snapshot.reference_dir),
                        "recorded_workflow": bundle.reference_snapshot.recorded_workflow,
                        "total_nodes": bundle.reference_snapshot.total_nodes,
                        "mature_nodes": bundle.reference_snapshot.mature_nodes,
                        "terminal_failures": bundle.reference_snapshot.terminal_failures,
                        "in_progress_nodes": bundle.reference_snapshot.in_progress_nodes,
                        "shared_files": list(bundle.reference_snapshot.shared_files),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )


def _copy_tree_filtered(src_dir: Path, dst_dir: Path) -> None:
    for root, dirnames, filenames in os.walk(src_dir):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_MOUNT_NAMES]
        rel_root = Path(root).relative_to(src_dir)
        target_root = dst_dir / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            if fname in _SKIP_MOUNT_NAMES or fname.endswith((".pyc", ".pyo")):
                continue
            src_file = Path(root) / fname
            if src_file.is_file() and not src_file.is_symlink():
                shutil.copy2(src_file, target_root / fname)
