# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Multi-branch `M0..M3` cross-section rendering, zero-touch reference snapshots, and context loading."""

from __future__ import annotations

import ast
import re
import shutil
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import TemplateError
from jinja2 import nodes as jnodes

from forersi.config import WorkflowConfig
from forersi.utils.prompt_renderer import build_prompt_environment
from forersi.workflow_runtimes import turn1_briefing
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow, ReferenceSession
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.state_graph import StateGraph
from forersi.workflow_runtimes.task_state import read_reference_landmarks
from forersi.workflow_runtimes.telemetry_header import build_zero_prose_telemetry_header

from .ast_probe import (
    discover_boolean_mode_flags,
    is_distinct_branch_variant,
    render_ast_probed,
)
from .graph_contracts import match_role_for_graph
from .models import ContextDocument, ReferenceRealitySnapshot, StateGraphSummary
from .schema_and_ast import collect_template_chain_asts, get_cached_prompt_environment

__all__ = [
    "CompanionSidecarSpec",
    "collect_check_context_documents",
    "deduplicate_shared_principle_blocks",
    "render_core_principles_text",
    "render_neutral_cross_sections",
    "snapshot_reference_reality_in_sandbox",
]

type DriftAuditor = Callable[..., tuple[list[str], list[str]]]

_SHARED_INSPECTABLE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cu",
        ".h",
        ".hpp",
        ".j2",
        ".json",
        ".md",
        ".py",
        ".rs",
        ".sh",
        ".sql",
        ".toml",
        ".txt",
        ".yaml",
        ".yml",
    }
)
_SKIPPED_CONTEXT_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "messages",
        "node_modules",
        "state",
    }
)
_RESIDENT_COORDINATOR_ONLY_TEMPLATES: frozenset[str] = frozenset(
    {
        "coordinator/arbitrate_escalation.j2",
        "coordinator/review_checkpoint.j2",
        "coordinator/verify_closeout.j2",
    }
)
_MAX_SINGLE_DOCUMENT_BYTES = 8_000_000
_SHARED_PRINCIPLES_MARKER_RE = re.compile(
    r"\[Inherits Shared Principles :: principles/core_principles\.j2 \(verbatim in [^\]]+\)\]"
)


@dataclass(frozen=True, slots=True)
class CompanionSidecarSpec:
    """Mounted read-only companion sidecar metadata for cross-section rendering and AST checks."""

    role_name: str
    sidecar_name: str
    sidecar_obj: BaseWorkflow
    agent_instance: BaseAgent
    prompts_dirs: tuple[Path, ...]
    prompt_prefixes: tuple[str, ...]
    templates_checked: int
    branches_checked: int
    graph_summary: StateGraphSummary | None
    package_dir: Path | None = None


# ------------------------------------------------------------------
# Multi-branch `M0..M3` cross-section rendering & principle deduplication
# ------------------------------------------------------------------


def render_core_principles_text(prompts_dirs: Sequence[Path] = ()) -> str:
    """Render the shared static `principles/core_principles.j2` block once for exact deduplication."""
    env = (
        get_cached_prompt_environment(prompts_dirs)
        if prompts_dirs
        else build_prompt_environment(())
    )
    if env.loader is None:
        return ""
    with suppress(TemplateError):
        return str(env.get_template("principles/core_principles.j2").render()).strip()
    return ""


def deduplicate_shared_principle_blocks(
    sections: Mapping[str, str],
    core_principles_text: str,
    *,
    existing_anchor: str | None = None,
) -> tuple[dict[str, str], str | None]:
    """Replace repeated static `core_principles.j2` blocks with an exact reference to the anchor section."""
    if not core_principles_text:
        return dict(sections), existing_anchor
    anchor_title = existing_anchor
    deduped: dict[str, str] = {}
    for title, body in sections.items():
        has_verbatim = core_principles_text in body
        has_existing_marker = bool(_SHARED_PRINCIPLES_MARKER_RE.search(body))
        if not has_verbatim and not has_existing_marker:
            deduped[title] = body
            continue
        if has_verbatim and anchor_title is None:
            anchor_title = title
            deduped[title] = body
            continue
        if anchor_title is None:
            deduped[title] = body
            continue
        marker = (
            f"[Inherits Shared Principles :: principles/core_principles.j2 "
            f"(verbatim in {anchor_title})]"
        )
        updated = body.replace(core_principles_text, marker) if has_verbatim else body
        if has_existing_marker:
            updated = _SHARED_PRINCIPLES_MARKER_RE.sub(
                lambda _, replacement=marker: replacement,
                updated,
            )
        deduped[title] = updated
    return deduped, anchor_title


def render_neutral_cross_sections(
    *,
    workflow_obj: BaseWorkflow,
    workflow_name: str,
    task_path: Path,
    prompts_dirs: Sequence[Path],
    state_graphs: Sequence[StateGraph[Any]],
    role_instances: Mapping[str, BaseAgent],
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    companion_specs: Sequence[CompanionSidecarSpec] = (),
    has_explicit_references: bool = False,
    drift_auditor: DriftAuditor,
    sandbox_reference_copies: Sequence[tuple[str, Path]] = (),
) -> tuple[dict[str, str], list[str], list[str]]:
    """Render 100% untruncated `M0..M3` cross-sections and zero-prose telemetry projections."""
    raw_sections: dict[str, str] = {}
    violations: list[str] = []
    advisories: list[str] = []
    all_workflow_tools = {
        tool_name: schema
        for tools_map in role_schemas.values()
        for tool_name, schema in tools_map.items()
    }

    def record_section(
        role: str,
        title: str,
        text: str,
        *,
        audit_text: str | None = None,
        shared: bool = False,
        skip_drift_audit: bool = False,
    ) -> None:
        cleaned_text = text.strip("\n")
        raw_sections[title] = cleaned_text
        if skip_drift_audit:
            return
        schemas = all_workflow_tools if shared else role_schemas.get(role)
        target_text = cleaned_text if audit_text is None else audit_text
        if schemas is not None and target_text.strip():
            drift_v, drift_a = drift_auditor(
                f"{workflow_name}::{title}",
                target_text,
                schemas,
                workflow_all_role_schemas=role_schemas,
            )
            violations.extend(drift_v)
            advisories.extend(drift_a)

    env = get_cached_prompt_environment(prompts_dirs) if prompts_dirs else None
    core_principles_text = render_core_principles_text(prompts_dirs)
    render_role_fn = getattr(workflow_obj, "render_role_prompt", None)
    common_system_text = ""

    if env is not None and env.loader is not None:
        with suppress(TemplateError):
            if callable(render_role_fn):
                rendered_common = render_role_fn("common/system.j2")
            else:
                rendered_common = env.get_template("common/system.j2").render(
                    workflow_name=workflow_name
                )
            common_system_text = str(rendered_common).strip()
            record_section("common", "Team :: COMMON_SYSTEM (M0)", common_system_text, shared=True)

    for role_name, agent in role_instances.items():
        raw_system = (agent.system_prompt or "").strip()
        if not raw_system:
            continue
        if core_principles_text and raw_system.count(core_principles_text) > 1:
            violations.append(
                f"[{workflow_name}::{role_name} :: SYSTEM (M0)] Duplicate "
                f"`principles/core_principles.j2` inclusion ({raw_system.count(core_principles_text)}x) "
                "in merged role system prompt; include it once in `common/system.j2`."
            )
        if common_system_text and common_system_text in raw_system:
            role_only_prompt = raw_system.replace(common_system_text, "").strip()
            display_prompt = f"[Inherits Team :: COMMON_SYSTEM (M0)]\n\n{role_only_prompt}"
        else:
            role_only_prompt = raw_system
            display_prompt = raw_system
        record_section(
            role_name,
            f"{role_name} :: SYSTEM (M0)",
            display_prompt,
            audit_text=role_only_prompt,
        )

    if env is not None:
        render_graph_and_extra_templates(
            env=env,
            workflow_obj=workflow_obj,
            workflow_name=workflow_name,
            task_path=task_path,
            prompts_dirs=prompts_dirs,
            state_graphs=state_graphs,
            role_instances=role_instances,
            role_schemas=role_schemas,
            has_explicit_references=has_explicit_references,
            record_section=record_section,
            violations=violations,
            advisories=advisories,
        )

    for spec in companion_specs:
        raw_comp_sys = (spec.agent_instance.system_prompt or "").strip()
        if core_principles_text and raw_comp_sys.count(core_principles_text) > 1:
            violations.append(
                f"[{workflow_name}::{spec.role_name} :: SYSTEM] Duplicate "
                f"`principles/core_principles.j2` inclusion ({raw_comp_sys.count(core_principles_text)}x) "
                "in merged companion sidecar system prompt."
            )
        render_companion_sidecar_sections(
            spec=spec,
            parent_workflow_obj=workflow_obj,
            common_system_text=common_system_text,
            task_path=task_path,
            role_schemas=role_schemas,
            record_section=record_section,
            advisories=advisories,
        )

    render_oversight_sections(
        workflow_obj=workflow_obj,
        role_instances=role_instances,
        record_section=record_section,
        sandbox_reference_copies=sandbox_reference_copies,
    )

    deduped_sections, _ = deduplicate_shared_principle_blocks(raw_sections, core_principles_text)
    return deduped_sections, violations, advisories


def render_graph_and_extra_templates(
    *,
    env: Any,
    workflow_obj: BaseWorkflow,
    workflow_name: str,
    task_path: Path,
    prompts_dirs: Sequence[Path],
    state_graphs: Sequence[StateGraph[Any]],
    role_instances: Mapping[str, BaseAgent],
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    has_explicit_references: bool,
    record_section: Callable[..., None],
    violations: list[str],
    advisories: list[str],
) -> None:
    """Render all `StateGraph` step templates, boolean mode variants, and standalone `.j2` files."""
    rendered_templates: set[str] = set()
    rendered_bodies_by_template: dict[str, list[str]] = defaultdict(list)
    extended_parents: set[str] = set()
    role_by_prefix = {role.lower(): role for role in role_schemas}
    for role_name, instance in role_instances.items():
        cls_prefix = type(instance).__name__.removesuffix("Agent").lower()
        if cls_prefix:
            role_by_prefix.setdefault(cls_prefix, role_name)

    for root in prompts_dirs:
        for j2_path in root.rglob("*.j2"):
            with suppress(TemplateError):
                rel_name = j2_path.relative_to(root).as_posix()
                chain = collect_template_chain_asts(env, rel_name)
                if chain:
                    for ext_node in chain[0].find_all(jnodes.Extends):
                        if isinstance(ext_node.template, jnodes.Const) and isinstance(
                            ext_node.template.value, str
                        ):
                            extended_parents.add(ext_node.template.value)

    for graph in state_graphs:
        owning_role, _ = match_role_for_graph(graph, role_schemas)
        total_specs = len(graph.specs)
        pending_branch_probes: list[tuple[str, str, str, tuple[str, ...], Mapping[str, Any]]] = []

        for idx, step_spec in enumerate(graph.specs.values()):
            if not step_spec.template:
                continue
            milestone = step_milestone_tag(idx, total_specs)
            title = f"{owning_role} :: {step_spec.state} ({milestone})"
            exit_tools = tuple(sorted(step_spec.exit_tools))
            step_overrides = infer_state_context_overrides(
                state_name=str(step_spec.state),
                exit_tools=exit_tools,
                workflow_obj=workflow_obj,
                has_explicit_references=has_explicit_references,
            )
            try:
                rendered_step = render_ast_probed(
                    env,
                    step_spec.template,
                    workflow_obj,
                    task_path,
                    role_schemas.get(owning_role, {}),
                    exit_tools,
                    context_overrides=step_overrides,
                )
                record_section(owning_role, title, rendered_step)
                rendered_templates.add(step_spec.template)
                rendered_bodies_by_template[step_spec.template].append(rendered_step)
                pending_branch_probes.append(
                    (
                        str(step_spec.state),
                        milestone,
                        step_spec.template,
                        exit_tools,
                        step_overrides,
                    )
                )
            except (TemplateError, TypeError, AttributeError, ValueError) as err:
                violations.append(f"[{workflow_name}::{title}] {err}")

        # Stage: probe uncovered boolean mode flags (such as `menu_mode=true` or `compaction_reanchor_due=true`).
        for (
            state_label,
            milestone,
            template_rel,
            exit_tools,
            base_overrides,
        ) in pending_branch_probes:
            probe_template_boolean_variants(
                env=env,
                template_rel=template_rel,
                owning_role=owning_role,
                state_label=state_label,
                milestone=milestone,
                workflow_obj=workflow_obj,
                task_path=task_path,
                tool_schemas=role_schemas.get(owning_role, {}),
                exit_tools=exit_tools,
                base_overrides=base_overrides,
                existing_bodies=rendered_bodies_by_template[template_rel],
                record_section=record_section,
            )

    uses_resident_coord = bool(
        getattr(type(workflow_obj), "uses_resident_coordinator", False)
        and getattr(workflow_obj, "attached_parent", None) is None
    )
    for root in prompts_dirs:
        for j2_path in sorted(root.rglob("*.j2")):
            rel_name = j2_path.relative_to(root).as_posix()
            if rel_name in (rendered_templates | extended_parents):
                continue
            if rel_name.startswith(("common/", "principles/")) or rel_name.endswith("/system.j2"):
                continue
            if not uses_resident_coord and rel_name in _RESIDENT_COORDINATOR_ONLY_TEMPLATES:
                continue
            owning_role = role_by_prefix.get(rel_name.split("/", 1)[0])
            if owning_role is None:
                continue
            milestone = "M0" if "parse_task" in rel_name else "M1"
            state_label = Path(rel_name).stem.upper()
            title = f"{owning_role} :: {state_label} ({milestone})"
            try:
                rendered_extra = render_ast_probed(
                    env,
                    rel_name,
                    workflow_obj,
                    task_path,
                    role_schemas.get(owning_role, {}),
                )
                record_section(owning_role, title, rendered_extra)
                rendered_templates.add(rel_name)
                rendered_bodies_by_template[rel_name].append(rendered_extra)
                probe_template_boolean_variants(
                    env=env,
                    template_rel=rel_name,
                    owning_role=owning_role,
                    state_label=state_label,
                    milestone=milestone,
                    workflow_obj=workflow_obj,
                    task_path=task_path,
                    tool_schemas=role_schemas.get(owning_role, {}),
                    exit_tools=(),
                    base_overrides={},
                    existing_bodies=rendered_bodies_by_template[rel_name],
                    record_section=record_section,
                )
            except (TemplateError, TypeError, AttributeError, ValueError) as err:
                advisories.append(f"[{workflow_name}::{rel_name}] AST-probed render skipped: {err}")


def render_companion_sidecar_sections(
    *,
    spec: CompanionSidecarSpec,
    parent_workflow_obj: BaseWorkflow,
    common_system_text: str,
    task_path: Path,
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    record_section: Callable[..., None],
    advisories: list[str],
) -> None:
    """Render system and turn-review prompt cross-sections for one companion sidecar role."""
    milestone = "M2" if spec.role_name == "Checker" else "M3"
    resolve_target_fn = getattr(spec.sidecar_obj, "resolve_target_session_dir", None)
    resolved_target_dir = (
        resolve_target_fn()
        if callable(resolve_target_fn)
        else parent_workflow_obj.session_directory
    ) or parent_workflow_obj.session_directory
    sidecar_overrides = {
        "target_session_directory": resolved_target_dir,
        "operator_intent_path": resolved_target_dir / "shared" / "operator_intent.md",
    }
    raw_companion_sys = (spec.agent_instance.system_prompt or "").strip()
    if raw_companion_sys:
        sidecar_common = ""
        sidecar_render_fn = getattr(spec.sidecar_obj, "render_role_prompt", None)
        if callable(sidecar_render_fn):
            with suppress(Exception):
                sidecar_common = str(sidecar_render_fn("common/system.j2")).strip()
        stripped_sys = raw_companion_sys
        inherits_common = False
        if common_system_text and common_system_text in stripped_sys:
            stripped_sys = stripped_sys.replace(common_system_text, "").strip()
            inherits_common = True
        elif sidecar_common and sidecar_common == common_system_text:
            stripped_sys = stripped_sys.replace(sidecar_common, "").strip()
            inherits_common = True
        if inherits_common and stripped_sys != raw_companion_sys:
            companion_display = f"[Inherits Team :: COMMON_SYSTEM (M0)]\n\n{stripped_sys}"
        else:
            companion_display = raw_companion_sys
        if sidecar_common and sidecar_common in raw_companion_sys:
            audit_body = raw_companion_sys.replace(sidecar_common, "").strip()
        else:
            audit_body = stripped_sys
        record_section(
            spec.role_name,
            f"{spec.role_name} :: SYSTEM ({milestone})",
            companion_display,
            audit_text=audit_body,
        )

    sidecar_env = get_cached_prompt_environment(spec.prompts_dirs)
    seen_companion_tpls: set[str] = set()
    companion_bodies_by_tpl: dict[str, list[str]] = defaultdict(list)
    for root in spec.sidecar_obj.prompts_dirs:
        resolved_root = Path(root).resolve()
        for prefix in spec.prompt_prefixes:
            prefix_dir = resolved_root / prefix
            if not prefix_dir.is_dir():
                continue
            for j2_path in sorted(prefix_dir.rglob("*.j2")):
                rel_name = j2_path.relative_to(resolved_root).as_posix()
                if rel_name in seen_companion_tpls or rel_name.endswith("/system.j2"):
                    continue
                seen_companion_tpls.add(rel_name)
                state_label = j2_path.stem.upper()
                step_title = f"{spec.role_name} :: {state_label} ({milestone})"
                try:
                    rendered_companion_step = render_ast_probed(
                        sidecar_env,
                        rel_name,
                        spec.sidecar_obj,
                        task_path,
                        role_schemas.get(spec.role_name, {}),
                        context_overrides=sidecar_overrides,
                    )
                    record_section(spec.role_name, step_title, rendered_companion_step)
                    companion_bodies_by_tpl[rel_name].append(rendered_companion_step)
                    probe_template_boolean_variants(
                        env=sidecar_env,
                        template_rel=rel_name,
                        owning_role=spec.role_name,
                        state_label=state_label,
                        milestone=milestone,
                        workflow_obj=spec.sidecar_obj,
                        task_path=task_path,
                        tool_schemas=role_schemas.get(spec.role_name, {}),
                        exit_tools=(),
                        base_overrides=sidecar_overrides,
                        existing_bodies=companion_bodies_by_tpl[rel_name],
                        record_section=record_section,
                    )
                except (TemplateError, TypeError, AttributeError, ValueError) as err:
                    advisories.append(
                        f"[{spec.sidecar_name}::{rel_name}] AST-probed render skipped: {err}"
                    )


def probe_template_boolean_variants(
    *,
    env: Any,
    template_rel: str,
    owning_role: str,
    state_label: str,
    milestone: str,
    workflow_obj: BaseWorkflow,
    task_path: Path,
    tool_schemas: Mapping[str, Any],
    exit_tools: tuple[str, ...],
    base_overrides: Mapping[str, Any],
    existing_bodies: list[str],
    record_section: Callable[..., None],
) -> None:
    """Flip discovered boolean mode flags on `template_rel` and record distinct non-empty variants.

    Called by `render_graph_and_extra_templates` and `render_companion_sidecar_sections` so graph
    steps, standalone non-graph templates, and companion sidecar review templates all exercise
    conditional branches such as `menu_mode=true` and `compaction_reanchor_due=true`.
    """
    for flag_name, default_bool in discover_boolean_mode_flags(env, template_rel):
        flipped_val = not default_bool
        with suppress(TemplateError, TypeError, AttributeError, ValueError):
            variant_body = render_ast_probed(
                env,
                template_rel,
                workflow_obj,
                task_path,
                tool_schemas,
                exit_tools,
                context_overrides={**base_overrides, flag_name: flipped_val},
            )
            if is_distinct_branch_variant(variant_body, existing_bodies):
                flag_literal = "true" if flipped_val else "false"
                variant_title = (
                    f"{owning_role} :: {state_label} [{flag_name}={flag_literal}] ({milestone})"
                )
                record_section(owning_role, variant_title, variant_body)
                existing_bodies.append(variant_body)


def render_oversight_sections(
    *,
    workflow_obj: BaseWorkflow,
    role_instances: Mapping[str, BaseAgent],
    record_section: Callable[..., None],
    sandbox_reference_copies: Sequence[tuple[str, Path]] = (),
) -> None:
    """Render cold-start `Zero-Prose Telemetry Header`, `Turn1Briefing`, and any real reference copies."""
    lead_agent = next(
        (agent for name, agent in role_instances.items() if name != "Coordinator"),
        next(iter(role_instances.values()), None),
    )
    sample_briefing = turn1_briefing.Turn1Briefing(
        kind="kick",
        attribution_categories=("workflow_contract_defect",),
        clarified_stage_goal="Verify Turn1Briefing rendering.",
        applicable_principles=("Read primary evidence directly on disk.",),
        invariants_and_acceptance=("Preserve invariants.",),
        verified_code_and_env_facts=(
            turn1_briefing.VerifiedFact(
                source=str(workflow_obj.session_directory),
                fact="Sandbox verified.",
            ),
        ),
        falsified_dead_ends=(
            turn1_briefing.DeadEndAutopsy(
                attempted_route="Unverified shortcut",
                physical_falsification="Blocked.",
            ),
        ),
    )
    role_tag = lead_agent.role_name if lead_agent is not None else "Team"
    record_section(
        role_tag,
        "Oversight :: Zero-Prose Telemetry Header (M3)",
        build_zero_prose_telemetry_header(workflow_obj.session_directory),
        shared=True,
        skip_drift_audit=True,
    )
    handoff_sections = workflow_obj.handoff_sections(lead_agent) if lead_agent else ()
    reanchor_paths = workflow_obj.compaction_reanchor_paths(lead_agent) if lead_agent else ()
    record_section(
        role_tag,
        "Oversight :: Turn1Briefing (M3)",
        turn1_briefing.render_turn1_briefing_markdown(
            "Fresh restart after a mid-turn reset:",
            handoff_sections,
            reanchor_paths,
            briefing=sample_briefing,
        ),
        shared=True,
        skip_drift_audit=True,
    )
    for ref_name, sandbox_ref_dir in sandbox_reference_copies:
        if not (sandbox_ref_dir / "explorations" / "lineage.sqlite3").is_file():
            continue
        with suppress(Exception):
            ref_header = build_zero_prose_telemetry_header(
                sandbox_ref_dir,
                wake_reasons=("scheduled_adaptive_checkin",),
            )
            record_section(
                role_tag,
                f"Oversight :: Reference Telemetry Snapshot [{ref_name}] (M3)",
                ref_header,
                shared=True,
                skip_drift_audit=True,
            )


def step_milestone_tag(index: int, total_specs: int) -> str:
    """Assign `M0` (entry), `M1` (active loop), or `M2` (settlement) milestone tags."""
    if index == 0:
        return "M0"
    if index >= total_specs - 2:
        return "M2"
    return "M1"


def infer_state_context_overrides(
    *,
    state_name: str,
    exit_tools: tuple[str, ...],
    workflow_obj: BaseWorkflow,
    has_explicit_references: bool,
) -> dict[str, Any]:
    """Infer causal template context overrides implied by a `StateGraph` state and its exit tools."""
    overrides: dict[str, Any] = {}
    lowered_state = state_name.lower()
    if "study_primary" in lowered_state and has_explicit_references:
        overrides["study_mode"] = "refresh_reference_ceiling"
    targets_reference_adoption = "adopt_reference" in lowered_state or any(
        "reference_adoption" in tool or "no_viable_reference" in tool for tool in exit_tools
    )
    if targets_reference_adoption:
        overrides["can_adopt_references"] = True
        if workflow_obj.reference_sessions:
            overrides["reference_sessions"] = workflow_obj.reference_sessions
        elif not has_explicit_references:
            overrides["reference_sessions"] = [
                ReferenceSession(
                    name="<reference_session>",
                    directory=workflow_obj.session_directory.parent / "<reference_session>",
                )
            ]
    return overrides


# ------------------------------------------------------------------
# Zero-touch `--reference` sandbox byte-copy & context document loader
# ------------------------------------------------------------------


def snapshot_reference_reality_in_sandbox(
    reference_directories: Sequence[Path],
    sandbox_snapshot_root: Path,
    *,
    recorded_specs: Mapping[Path, str | None] | None = None,
) -> tuple[
    tuple[ReferenceRealitySnapshot, ...],
    tuple[tuple[str, Path], ...],
    list[str],
    list[str],
]:
    """Byte-copy `--reference` `lineage.sqlite3` (`+ -wal`) into `sandbox_snapshot_root` and inspect read-only.

    SQLite WAL `?mode=ro` directly on a source directory creates/deletes `-wal`/`-shm` (mutating
    directory `st_mtime_ns`) and raises `sqlite3.OperationalError` on `0o500` or read-only NFS trees
    with unmerged WAL frames. Pure `shutil.copyfile` byte-copies into `sandbox_snapshot_root` first
    so the source `--reference` tree experiences zero byte and zero `st_mtime_ns` touch while full
    unmerged WAL frames replay cleanly inside the temporary sandbox. Also runs a zero-token
    `ast.parse` syntax and top-level import check across `--reference/shared/*.py`.
    """
    snapshots: list[ReferenceRealitySnapshot] = []
    sandbox_copies: list[tuple[str, Path]] = []
    violations: list[str] = []
    advisories: list[str] = []

    for idx, ref_dir in enumerate(reference_directories, start=1):
        resolved_ref = ref_dir.expanduser().resolve()
        if not resolved_ref.is_dir():
            continue

        recorded_spec = (recorded_specs or {}).get(resolved_ref)
        shared_files = _iter_inspectable_tree_files(
            resolved_ref / "shared",
            suffixes=_SHARED_INSPECTABLE_SUFFIXES,
        )
        kb_files = _iter_inspectable_tree_files(
            resolved_ref / "knowledge_base",
            suffixes=frozenset({".md"}),
        )
        shared_total_bytes = 0
        shared_py_modules = {
            rel_posix[:-3].replace("/", ".")
            for rel_posix, _ in shared_files
            if rel_posix.endswith(".py")
        }
        for rel_posix, file_path in shared_files:
            with suppress(OSError):
                shared_total_bytes += file_path.stat().st_size
            if file_path.suffix.lower() == ".py":
                _check_shared_python_ast(
                    ref_name=resolved_ref.name,
                    rel_posix=rel_posix,
                    file_path=file_path,
                    sibling_shared_modules=shared_py_modules,
                    violations=violations,
                    advisories=advisories,
                )

        kb_total_bytes = 0
        for _, file_path in kb_files:
            with suppress(OSError):
                kb_total_bytes += file_path.stat().st_size

        src_db = resolved_ref / "explorations" / "lineage.sqlite3"
        if not src_db.is_file():
            snapshots.append(
                ReferenceRealitySnapshot(
                    name=resolved_ref.name,
                    source_directory=resolved_ref,
                    recorded_workflow_spec=recorded_spec,
                    has_lineage_db=False,
                    shared_file_count=len(shared_files),
                    shared_total_bytes=shared_total_bytes,
                    kb_article_count=len(kb_files),
                    kb_total_bytes=kb_total_bytes,
                )
            )
            continue

        dst_ref_dir = (sandbox_snapshot_root / f"{idx:02d}-{resolved_ref.name}").resolve()
        dst_exp_dir = dst_ref_dir / "explorations"
        dst_exp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(src_db, dst_exp_dir / "lineage.sqlite3")

        src_wal = resolved_ref / "explorations" / "lineage.sqlite3-wal"
        wal_replayed = False
        if src_wal.is_file():
            shutil.copyfile(src_wal, dst_exp_dir / "lineage.sqlite3-wal")
            with suppress(OSError):
                wal_replayed = src_wal.stat().st_size > 0

        _copy_optional_reference_metadata(resolved_ref, dst_ref_dir)
        sandbox_copies.append((resolved_ref.name, dst_ref_dir))

        try:
            pool = ExplorationPool(dst_ref_dir, read_only=True)
            items = pool.list()
        except Exception as exc:
            advisories.append(
                f"[Ref ({resolved_ref.name}) :: explorations/lineage.sqlite3] "
                f"Could not inspect sandbox SQLite copy ({type(exc).__name__}: {exc})."
            )
            snapshots.append(
                ReferenceRealitySnapshot(
                    name=resolved_ref.name,
                    source_directory=resolved_ref,
                    recorded_workflow_spec=recorded_spec,
                    has_lineage_db=True,
                    wal_replayed=wal_replayed,
                    shared_file_count=len(shared_files),
                    shared_total_bytes=shared_total_bytes,
                    kb_article_count=len(kb_files),
                    kb_total_bytes=kb_total_bytes,
                )
            )
            continue

        snapshots.append(
            _build_reference_snapshot_from_items(
                ref_name=resolved_ref.name,
                source_directory=resolved_ref,
                sandbox_ref_dir=dst_ref_dir,
                recorded_spec=recorded_spec,
                wal_replayed=wal_replayed,
                items=items,
                shared_file_count=len(shared_files),
                shared_total_bytes=shared_total_bytes,
                kb_article_count=len(kb_files),
                kb_total_bytes=kb_total_bytes,
            )
        )

    return tuple(snapshots), tuple(sandbox_copies), violations, advisories


def _copy_optional_reference_metadata(src_ref: Path, dst_ref: Path) -> None:
    """Byte-copy lightweight metadata files into `dst_ref` without touching `src_ref` timestamps."""
    optional_rel_paths = (
        Path("shared") / "reference_landmarks.json",
        Path("shared") / "target_profile.md",
        Path("shared") / "operator_intent.md",
        Path(WorkflowConfig.RUNTIME_DIR_NAME) / WorkflowConfig.SESSION_RECORD_NAME,
        Path(WorkflowConfig.RUNTIME_DIR_NAME) / "usage.json",
    )
    for rel in optional_rel_paths:
        src_file = src_ref / rel
        if src_file.is_file():
            dst_file = dst_ref / rel
            dst_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with suppress(OSError):
                shutil.copyfile(src_file, dst_file)
    src_task_dir = src_ref / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    if src_task_dir.is_dir():
        for rev_file in sorted(src_task_dir.glob("revision_*.json")):
            if rev_file.is_file():
                dst_rev = dst_ref / WorkflowConfig.RUNTIME_DIR_NAME / "task" / rev_file.name
                dst_rev.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with suppress(OSError):
                    shutil.copyfile(rev_file, dst_rev)


def _check_shared_python_ast(
    *,
    ref_name: str,
    rel_posix: str,
    file_path: Path,
    sibling_shared_modules: set[str],
    violations: list[str],
    advisories: list[str],
) -> None:
    """Verify Python syntax and local `shared.*` top-level imports in `--reference/shared/*.py`."""
    try:
        source_text = file_path.read_bytes().decode("utf-8")
        tree = ast.parse(source_text, filename=str(file_path))
    except SyntaxError as err:
        lineno = err.lineno or 1
        violations.append(
            f"[Ref ({ref_name}) :: shared/{rel_posix}:{lineno}] Python SyntaxError: {err.msg}"
        )
        return
    except (OSError, UnicodeDecodeError) as err:
        advisories.append(f"[Ref ({ref_name}) :: shared/{rel_posix}] Could not parse UTF-8: {err}")
        return

    depth = rel_posix.count("/")
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom):
            if stmt.level and stmt.level > depth + 1:
                advisories.append(
                    f"[Ref ({ref_name}) :: shared/{rel_posix}:{stmt.lineno}] "
                    "Top-level relative import climbs above `shared/` root."
                )
            elif stmt.level == 0 and stmt.module and stmt.module.startswith("shared."):
                sub_mod = stmt.module.removeprefix("shared.")
                if (
                    sub_mod not in sibling_shared_modules
                    and f"{sub_mod}.__init__" not in sibling_shared_modules
                ):
                    advisories.append(
                        f"[Ref ({ref_name}) :: shared/{rel_posix}:{stmt.lineno}] "
                        f"Top-level import `{stmt.module}` has no matching `shared/{sub_mod.replace('.', '/')}.py`."
                    )


def _format_item_valid_measurements(item: ExplorationItem) -> str:
    """Summarize up to 4 valid measurements on `item`."""
    valid = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    if not valid:
        return (item.experiment_summary or "no valid numeric measurements").strip()
    parts = [f"`{m.condition}` / `{m.metric}` = `{m.value:g}` {m.unit}".strip() for m in valid[:4]]
    return "; ".join(parts)


def _build_reference_snapshot_from_items(
    *,
    ref_name: str,
    source_directory: Path,
    sandbox_ref_dir: Path,
    recorded_spec: str | None,
    wal_replayed: bool,
    items: Sequence[ExplorationItem],
    shared_file_count: int,
    shared_total_bytes: int,
    kb_article_count: int,
    kb_total_bytes: int,
) -> ReferenceRealitySnapshot:
    """Distill node counts, `#0` baseline, frontier scores, landmarks, and retired dead ends."""
    mature = [it for it in items if it.status == "mature"]
    retired = [it for it in items if it.status == "retired"]
    exploring = [it for it in items if it.status not in ("mature", "retired", "failed")]
    failed = [it for it in items if it.status == "failed"]

    baseline = next((it for it in items if it.exploration_id == "0"), None)
    baseline_summary = ""
    if baseline is not None:
        baseline_summary = (
            f"`{baseline.name}` (`{baseline.status}`): {_format_item_valid_measurements(baseline)}"
        )

    frontier_lines: list[str] = []
    for it in mature[-6:]:
        fam = f" [{it.mechanism_family}]" if it.mechanism_family else ""
        frontier_lines.append(
            f"`#{it.exploration_id}` `{it.name}`{fam}: {_format_item_valid_measurements(it)}"
        )

    landmark_lines: list[str] = []
    with suppress(Exception):
        for lm in read_reference_landmarks(sandbox_ref_dir):
            landmark_lines.append(
                f"[{lm.kind}] `{lm.label}` on `{lm.condition}` / `{lm.metric}`: "
                f"`{lm.value:g}` {lm.unit} ({lm.direction} is better)"
            )

    falsified_lines: list[str] = []
    for it in (*retired, *failed)[-8:]:
        fam = f" [{it.mechanism_family}]" if it.mechanism_family else ""
        why = (it.branch_stop_reason or it.experiment_summary or it.description or "").strip()
        short_why = " ".join(why.split())[:220]
        falsified_lines.append(f"`#{it.exploration_id}` `{it.name}`{fam}: {short_why}")

    return ReferenceRealitySnapshot(
        name=ref_name,
        source_directory=source_directory,
        recorded_workflow_spec=recorded_spec,
        has_lineage_db=True,
        wal_replayed=wal_replayed,
        total_nodes=len(items),
        mature_count=len(mature),
        retired_count=len(retired),
        exploring_count=len(exploring),
        failed_count=len(failed),
        baseline_summary=baseline_summary,
        frontier_summaries=tuple(frontier_lines),
        landmark_summaries=tuple(landmark_lines),
        falsified_summaries=tuple(falsified_lines),
        shared_file_count=shared_file_count,
        shared_total_bytes=shared_total_bytes,
        kb_article_count=kb_article_count,
        kb_total_bytes=kb_total_bytes,
    )


def _iter_inspectable_tree_files(
    root_dir: Path,
    *,
    suffixes: frozenset[str],
) -> list[tuple[str, Path]]:
    """Return sorted `(rel_posix, file_path)` pairs under `root_dir`, skipping hidden/transient dirs."""
    if not root_dir.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for file_path in root_dir.rglob("*"):
        if not file_path.is_file():
            continue
        rel_parts = file_path.relative_to(root_dir).parts
        if any(part in _SKIPPED_CONTEXT_DIRS or part.startswith(".") for part in rel_parts[:-1]):
            continue
        if file_path.name.startswith(".") or file_path.suffix.lower() not in suffixes:
            continue
        found.append((file_path.relative_to(root_dir).as_posix(), file_path))
    found.sort(key=lambda pair: pair[0])
    return found


def collect_check_context_documents(
    task_file: Path | None,
    reference_directories: Sequence[Path],
) -> tuple[ContextDocument, ...]:
    """Load 100% of `--task`, `--reference/shared/*`, and `--reference/knowledge_base/*.md` files."""
    documents: list[ContextDocument] = []

    if task_file is not None and task_file.expanduser().is_file():
        resolved_task = task_file.expanduser().resolve()
        content, byte_size, line_count, clipped = read_bounded_utf8_document(
            resolved_task,
            max_bytes=_MAX_SINGLE_DOCUMENT_BYTES,
        )
        documents.append(
            ContextDocument(
                category="task",
                title=f"Task :: {resolved_task.name}",
                path=resolved_task,
                content=content,
                byte_size=byte_size,
                line_count=line_count,
                clipped=clipped,
                priority_rank=0,
            )
        )

    for ref_dir in reference_directories:
        resolved_ref = ref_dir.expanduser().resolve()
        if not resolved_ref.is_dir():
            continue

        shared_candidates: list[tuple[int, str, Path]] = []
        for rel_posix, file_path in _iter_inspectable_tree_files(
            resolved_ref / "shared",
            suffixes=_SHARED_INSPECTABLE_SUFFIXES,
        ):
            rank = classify_shared_file_priority(rel_posix)
            shared_candidates.append((rank, rel_posix, file_path))
        shared_candidates.sort(key=lambda item: (item[0], item[1]))
        for rank, rel_posix, file_path in shared_candidates:
            content, byte_size, line_count, clipped = read_bounded_utf8_document(
                file_path,
                max_bytes=_MAX_SINGLE_DOCUMENT_BYTES,
            )
            documents.append(
                ContextDocument(
                    category="reference",
                    title=f"Ref ({resolved_ref.name}) :: shared/{rel_posix}",
                    path=file_path,
                    content=content,
                    byte_size=byte_size,
                    line_count=line_count,
                    clipped=clipped,
                    priority_rank=rank,
                )
            )

        kb_candidates: list[tuple[int, str, Path]] = []
        for rel_posix, file_path in _iter_inspectable_tree_files(
            resolved_ref / "knowledge_base",
            suffixes=frozenset({".md"}),
        ):
            kb_rank = 2 if Path(rel_posix).name == "index.md" else 5
            kb_candidates.append((kb_rank, rel_posix, file_path))
        kb_candidates.sort(key=lambda item: (item[0], item[1]))
        for kb_rank, rel_posix, file_path in kb_candidates:
            content, byte_size, line_count, clipped = read_bounded_utf8_document(
                file_path,
                max_bytes=_MAX_SINGLE_DOCUMENT_BYTES,
            )
            documents.append(
                ContextDocument(
                    category="reference",
                    title=f"Ref ({resolved_ref.name}) :: knowledge_base/{rel_posix}",
                    path=file_path,
                    content=content,
                    byte_size=byte_size,
                    line_count=line_count,
                    clipped=clipped,
                    priority_rank=kb_rank,
                )
            )
    return tuple(documents)


def classify_shared_file_priority(rel_posix: str) -> int:
    """Rank `--reference/shared/` files so charters, evaluators, locks, and daemons come first."""
    lowered = rel_posix.lower()
    base_name = Path(lowered).name
    is_top_level = "/" not in rel_posix
    if base_name in {
        "operator_intent.md",
        "decision_ledger.md",
        "experiment_runbook.md",
        "target_profile.md",
    }:
        return 1
    if any(
        token in base_name
        for token in ("eval", "verify", "judge", "score", "bench", "lock", "daemon", "runner")
    ):
        return 2 if is_top_level else 4
    if is_top_level and base_name.endswith((".md", ".sh", ".toml", ".json", ".yaml", ".yml")):
        return 3
    if is_top_level and "probe" not in base_name:
        return 4
    return 6 if is_top_level else 8


def read_bounded_utf8_document(
    path: Path,
    *,
    max_bytes: int,
) -> tuple[str, int, int, bool]:
    """Read UTF-8 text in full up to `max_bytes`, preserving head+tail only on oversized blobs."""
    raw_bytes = path.read_bytes()
    byte_size = len(raw_bytes)
    full_text = raw_bytes.decode("utf-8", errors="replace")
    line_count = len(full_text.splitlines())
    if byte_size <= max_bytes:
        return full_text, byte_size, line_count, False

    half = max_bytes // 2
    head_text = raw_bytes[:half].decode("utf-8", errors="replace")
    tail_text = raw_bytes[-half:].decode("utf-8", errors="replace")
    omitted_bytes = byte_size - (2 * half)
    bounded = (
        f"{head_text}\n\n"
        f"... [oversized file guard: omitted {omitted_bytes:,} middle bytes of {byte_size:,} B total] ...\n\n"
        f"{tail_text}"
    )
    return bounded, byte_size, line_count, True
