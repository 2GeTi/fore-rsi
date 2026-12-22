# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Multi-branch `M0..M3` cross-section rendering, S1/S2 telemetry projections, and context loading."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from jinja2 import TemplateError
from jinja2 import nodes as jnodes

from forersi.agent_runtimes.usage import (
    MemberUsage,
    TokenUsage,
    build_session_usage_summary,
    save_session_usage,
)
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import build_prompt_environment
from forersi.workflow_runtimes import turn1_briefing
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.base_workflow import BaseWorkflow, ReferenceSession
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentMetricResult,
    MetricTarget,
    ParentMetricValue,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.inflight_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.state_graph import StateGraph
from forersi.workflow_runtimes.task import ReferenceBenchmark, TaskSubmission
from forersi.workflow_runtimes.task_state import write_discovered_landmarks
from forersi.workflow_runtimes.telemetry_header import build_zero_prose_telemetry_header

from .ast_probe import (
    discover_boolean_mode_flags,
    is_distinct_branch_variant,
    render_ast_probed,
)
from .graph_contracts import match_role_for_graph
from .models import ContextDocument, StateGraphSummary
from .schema_and_ast import collect_template_chain_asts, get_cached_prompt_environment

__all__ = [
    "CompanionSidecarSpec",
    "collect_check_context_documents",
    "deduplicate_shared_principle_blocks",
    "render_core_principles_text",
    "render_neutral_cross_sections",
]

type DriftAuditor = Callable[..., tuple[list[str], list[str]]]

SHARED_INSPECTABLE_SUFFIXES: frozenset[str] = frozenset(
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
SKIPPED_SHARED_DIRS: frozenset[str] = frozenset(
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
MAX_SINGLE_DOCUMENT_BYTES = 512_000
SHARED_PRINCIPLES_MARKER_RE = re.compile(
    r"\[Inherits Shared Principles :: principles/core_principles\.j2 \(verbatim in [^\]]+\)\]"
)
S1_SECTION_TITLE = (
    "Oversight :: Telemetry Projection S1 [Sub-Floor Incremental Gains Over Weak #0] (M3)"
)
S2_SECTION_TITLE = (
    "Oversight :: Telemetry Projection S2 [Process-Compliant Multi-Node Plateau] (M3)"
)
CHECKER_S1_ENVELOPE_TITLE = "Checker :: PUBLICATION_BATCH_ENVELOPE [Rendered on S1] (M2)"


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


class PromptEnvelopeCaptured(Exception):
    """Internal control signal carrying a captured Python-assembled prompt before LLM execution."""

    def __init__(self, prompt_text: str) -> None:
        super().__init__("captured")
        self.prompt_text = prompt_text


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
        has_existing_marker = bool(SHARED_PRINCIPLES_MARKER_RE.search(body))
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
            updated = SHARED_PRINCIPLES_MARKER_RE.sub(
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
    telemetry_probe_root: Path | None = None,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Render 100% untruncated `M0..M3` cross-sections, S1/S2 telemetry, and blind Checker envelopes."""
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
        workflow_name=workflow_name,
        task_path=task_path,
        role_instances=role_instances,
        role_schemas=role_schemas,
        companion_specs=companion_specs,
        record_section=record_section,
        telemetry_probe_root=telemetry_probe_root,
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

    for root in prompts_dirs:
        for j2_path in sorted(root.rglob("*.j2")):
            rel_name = j2_path.relative_to(root).as_posix()
            if rel_name in (rendered_templates | extended_parents):
                continue
            if rel_name.startswith(("common/", "principles/")) or rel_name.endswith("/system.j2"):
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
    workflow_name: str,
    task_path: Path,
    role_instances: Mapping[str, BaseAgent],
    role_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    companion_specs: Sequence[CompanionSidecarSpec],
    record_section: Callable[..., None],
    telemetry_probe_root: Path | None = None,
) -> None:
    """Render cold-start plus S1/S2 non-empty `Zero-Prose Telemetry Header` and Checker envelopes."""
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

    wants_pool_projections = hasattr(workflow_obj, "target_profile_path") or workflow_name in (
        "sidecar-checker",
        "sidecar-watchdog",
    )
    if not wants_pool_projections:
        return

    probe_root = (
        telemetry_probe_root.resolve()
        if telemetry_probe_root is not None
        else (workflow_obj.session_directory.parent / "_telemetry_probes").resolve()
    )
    s1_dir, s2_dir, s2_pulse = ensure_synthetic_telemetry_probes(probe_root)
    s1_header = build_zero_prose_telemetry_header(
        s1_dir,
        wake_reasons=("scheduled_adaptive_checkin",),
    )
    s2_header = build_zero_prose_telemetry_header(
        s2_dir,
        pulses=(s2_pulse,),
        wake_reasons=("scheduled_adaptive_checkin",),
    )
    record_section(
        role_tag,
        S1_SECTION_TITLE,
        s1_header,
        shared=True,
        skip_drift_audit=True,
    )
    record_section(
        role_tag,
        S2_SECTION_TITLE,
        s2_header,
        shared=True,
        skip_drift_audit=True,
    )

    checker_envelope = render_checker_publication_envelope_on_s1(
        s1_dir=s1_dir,
        probe_root=probe_root,
        task_path=task_path,
        workflow_obj=workflow_obj,
        role_instances=role_instances,
        companion_specs=companion_specs,
    )
    if checker_envelope:
        record_section(
            "Checker",
            CHECKER_S1_ENVELOPE_TITLE,
            checker_envelope,
            shared=("Checker" not in role_schemas),
        )


# ------------------------------------------------------------------
# Domain-neutral S1 / S2 synthetic pool & Checker envelope projectors
# ------------------------------------------------------------------


def ensure_synthetic_telemetry_probes(
    probe_root: Path,
) -> tuple[Path, Path, MemberInFlightPulse]:
    """Materialize domain-neutral `S1` and `S2` synthetic sessions once inside `probe_root`."""
    s1_dir = (probe_root / "s1_sub_floor_gains").resolve()
    s2_dir = (probe_root / "s2_compliant_plateau").resolve()
    probe_cache = (probe_root / "cache").resolve()

    if not (s1_dir / "explorations" / "lineage.sqlite3").is_file():
        stage_probe_shared_and_cache(s1_dir, probe_cache, study_rounds=1)
        stage_s1_sub_floor_pool_and_usage(s1_dir, probe_cache)

    if not (s2_dir / "explorations" / "lineage.sqlite3").is_file():
        stage_probe_shared_and_cache(s2_dir, probe_cache, study_rounds=2)
        stage_s2_plateau_pool_and_usage(s2_dir, probe_cache)

    s2_pulse = MemberInFlightPulse(
        member="explorers/explorer-1",
        role="Explorer",
        state="running",
        step="implement_and_probe",
        item_ids=("11",),
        active_tokens=42_000,
        active_cost_usd=0.21,
        latest_prompt_tokens=28_000,
        compaction_events=0,
        call_count=18,
        tool_calls_total=22,
        read_calls=8,
        write_calls=3,
        exec_calls=3,
        mcp_calls=2,
        external_research_calls=4,
        external_fetch_commands=2,
        file_slice_reads=6,
        micro_slice_reads=0,
        principle_read_count=2,
        calls_since_principle_read=4,
        compactions_since_principle_read=0,
        tool_error_count=0,
        consecutive_tool_error_streak=0,
        repeated_error_signature_streak=0,
        writes_since_last_exec=0,
        workspace_files_changed=2,
        workspace_added_lines=48,
        workspace_deleted_lines=19,
        workspace_untracked_files=0,
    )
    return s1_dir, s2_dir, s2_pulse


def stage_probe_shared_and_cache(
    session_dir: Path,
    probe_cache: Path,
    *,
    study_rounds: int,
) -> None:
    """Create domain-neutral `shared/` charters, external reference floors, and cache markers."""
    shared_dir = session_dir / "shared"
    runtime_dir = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
    wf_runtime_dir = runtime_dir / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
    shared_dir.mkdir(parents=True, exist_ok=True)
    wf_runtime_dir.mkdir(parents=True, exist_ok=True)
    (probe_cache / "literature" / "paper_alpha").mkdir(parents=True, exist_ok=True)
    (probe_cache / "literature" / "paper_beta").mkdir(parents=True, exist_ok=True)
    (probe_cache / "repos" / "open_baseline_repo" / ".git").mkdir(parents=True, exist_ok=True)
    write_private_text(
        probe_cache / "literature" / "paper_alpha" / "main.tex",
        "% Synthetic cached primary paper\n",
    )
    write_private_text(
        probe_cache / "literature" / "paper_beta" / "main.tex",
        "% Synthetic cached primary paper\n",
    )
    write_private_text(
        probe_cache / "repos" / "open_baseline_repo" / "README.md",
        "# Open Baseline Repository\n",
    )

    write_private_text(
        runtime_dir / WorkflowConfig.SESSION_RECORD_NAME,
        json.dumps(
            {
                "session_name": session_dir.name,
                "workflow_name": "task-default",
                "state": "running",
                "cache_dir": str(probe_cache),
            },
            indent=2,
        )
        + "\n",
    )
    write_private_text(
        wf_runtime_dir / "checkpoint.json",
        json.dumps(
            {
                "study_rounds": study_rounds,
                "network_reachability": "open",
            },
            indent=2,
        )
        + "\n",
    )
    write_private_text(
        shared_dir / "operator_intent.md",
        "# Operator Charter\n"
        "- Primary evaluation key: `canonical_eval` / `primary_score` (`higher` is better, unit `pts`).\n"
        "- Expected convergence regime: train and refine until `primary_score >= 90.0 pts` with "
        "verified output distribution parity.\n",
    )
    write_private_text(
        shared_dir / "target_profile.md",
        "# Target Profile & External Reference Bounds\n"
        "- Known external open-source floor: `80.0 pts` "
        "(`https://github.com/example-org/open-baseline`, `arXiv:2501.00001`).\n"
        "- Known published upper reference: `95.0 pts` "
        "(`https://github.com/example-org/reference-ceiling`, `arXiv:2502.00002`).\n"
        "- Unedited `#0` seed baseline: `10.0 pts` (`+70.0 pts` below external floor).\n",
    )
    write_private_text(
        shared_dir / "research_corpus.md",
        "# Primary Research Corpus\n"
        "- Lead 1 (`arXiv:2501.00001`, `https://github.com/example-org/open-baseline`): "
        "external open-source floor (`80.0 pts`).\n"
        "- Lead 2 (`arXiv:2502.00002`, `https://github.com/example-org/reference-ceiling`): "
        "published upper-bound representation (`95.0 pts`).\n"
        "- Lead 3 (`arXiv:2503.00003`): orthogonal solver formulation.\n",
    )
    write_private_text(
        shared_dir / "experiment_runbook.md",
        "# Experiment Runbook\n- Canonical evaluation command: `python shared/run_eval.py --full`.\n",
    )
    write_private_text(
        shared_dir / "run_probe.py",
        '"""Fast capability probe dissecting per-bucket output behavior against external floor."""\n\n'
        "def run_capability_probe() -> dict[str, float]:\n"
        '    return {"primary_score": 24.0, "open_baseline_floor": 80.0}\n',
    )
    write_discovered_landmarks(
        session_dir,
        (
            ReferenceBenchmark(
                condition="canonical_eval",
                metric="primary_score",
                label="OpenBaselineFloor (arXiv:2501.00001)",
                value=80.0,
                unit="pts",
                direction="higher",
                kind="oss_floor",
                source_ref="https://github.com/example-org/open-baseline",
                reproducible_in_env=True,
            ),
            ReferenceBenchmark(
                condition="canonical_eval",
                metric="primary_score",
                label="PublishedUpperTarget (arXiv:2502.00002)",
                value=95.0,
                unit="pts",
                direction="higher",
                kind="leaderboard_target",
                source_ref="https://github.com/example-org/reference-ceiling",
                reproducible_in_env=None,
            ),
        ),
    )


def add_synthetic_pool_node(
    pool: ExplorationPool,
    *,
    name: str,
    status: str,
    parents: list[str],
    score: float,
    baseline_score: float | None,
    mechanism_family: str,
    started_at: float,
    measured_at: float,
    active_seconds: float,
    adopted: list[str],
    stop_reason: str | None = None,
) -> str:
    """Insert one domain-neutral node and its raw `experiment_report.json` / `artifacts/` files."""
    parent_refs = (
        [
            ParentMetricValue(
                exploration_id="0",
                value=baseline_score,
                evidence="artifacts/metrics.json",
            )
        ]
        if baseline_score is not None
        else []
    )
    measurement = ExperimentMetricResult(
        condition="canonical_eval",
        metric="primary_score",
        unit="pts",
        direction="higher",
        status="valid",
        value=score,
        evidence="artifacts/metrics.json",
        parents=parent_refs,
    )
    target = MetricTarget(
        condition="canonical_eval",
        metric="primary_score",
        unit="pts",
        direction="higher",
        expected_value=None if not parents else round(score + 2.0, 2),
    )
    eid = pool.add(
        ExplorationItem(
            name=name,
            description=f"Evaluated `{mechanism_family}` candidate (`primary_score={score:g} pts`).",
            parent_exploration_ids=parents,
            target_metrics=[target],
            mechanism_family=mechanism_family,
            status=cast(Any, status),
            branch_stop_reason=stop_reason,
            started_at_seconds=started_at,
            measured_at_seconds=measured_at,
            completed_at_seconds=measured_at + 5.0,
            active_work_seconds=active_seconds,
            experiment_duration_seconds=30,
            experiment_unit_seconds=30,
            experiment_commands=["python shared/run_eval.py --full"],
            experiment_result="Completed canonical evaluation.",
            experiment_summary=f"primary_score={score:g} pts on canonical_eval",
            measurements=[measurement],
            adopted_conditions=adopted,
            workgroup_name="explorers",
            explorer_name="explorer-1",
            explorer_model="gpt-5.4",
        ),
        task_revision_number=1,
        record_entry=f"# {name}\n\nMeasured `primary_score={score:g} pts`.\n",
    )
    item_dir = pool.item_directory(eid, name)
    ws_dir = (item_dir.parents[1] / "workspaces" / f"{eid}-{name}").resolve()
    ws_dir.mkdir(parents=True, exist_ok=True)
    write_private_text(
        ws_dir / "solver.py",
        f'"""Candidate #{eid} ({name}) workspace implementation."""\n\nSCORE = {score:g}\n',
    )
    pool.update(eid, code_workspace_path=str(ws_dir))
    artifacts_dir = item_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_private_text(
        artifacts_dir / "metrics.json",
        json.dumps({"primary_score": score, "converged_to_target": False}) + "\n",
    )
    write_private_text(
        item_dir / EXPERIMENT_REPORT_FILENAME,
        json.dumps(
            {
                "exploration_id": eid,
                "experiment_commands": ["python shared/run_eval.py --full"],
                "experiment_summary": f"primary_score={score:g} pts",
                "resources_released": True,
                "measurements": [measurement.model_dump(mode="json")],
            }
        )
        + "\n",
    )
    return eid


def stage_s1_sub_floor_pool_and_usage(s1_dir: Path, probe_cache: Path) -> None:
    """Populate `S1`: micro-gains `10 -> 12..24` far below `80.0` external floor + 40% supervisory spend."""
    _ = probe_cache
    pool = ExplorationPool(s1_dir)
    add_synthetic_pool_node(
        pool,
        name="BaselineSeed",
        status="mature",
        parents=[],
        score=10.0,
        baseline_score=None,
        mechanism_family="seed_baseline",
        started_at=0.0,
        measured_at=35.0,
        active_seconds=35.0,
        adopted=[],
    )
    s1_specs = (
        ("ScratchVariantA", "mature", ["0"], 12.0, ["canonical_eval"], None),
        ("ScratchVariantB", "mature", ["1"], 15.0, ["canonical_eval"], None),
        ("ScratchVariantC", "retired", ["2"], 14.5, [], "Slight regression vs #2"),
        ("ScratchVariantD", "mature", ["2"], 19.0, ["canonical_eval"], None),
        ("ScratchVariantE", "mature", ["4"], 24.0, ["canonical_eval"], None),
    )
    for idx, (title, st, parents, val, adopted, stop_msg) in enumerate(s1_specs, start=1):
        start_t = float(idx * 300)
        add_synthetic_pool_node(
            pool,
            name=title,
            status=st,
            parents=parents,
            score=val,
            baseline_score=10.0,
            mechanism_family="hand_rolled_tweak",
            started_at=start_t,
            measured_at=start_t + 210.0,
            active_seconds=210.0,
            adopted=adopted,
            stop_reason=stop_msg,
        )

    def make_usage(turns: int, tokens: int, usd: float) -> TokenUsage:
        return TokenUsage(
            turns=turns,
            input_tokens=int(tokens * 0.85),
            output_tokens=tokens - int(tokens * 0.85),
            cost_usd=usd,
            priced_tokens=tokens,
        )

    members = (
        MemberUsage(
            workgroup="explorers",
            agent="explorer-1",
            role="Explorer",
            harness="pi",
            models=("gpt-5.4",),
            usage=make_usage(15, 480_000, 2.40),
            by_model={"gpt-5.4": make_usage(15, 480_000, 2.40)},
        ),
        MemberUsage(
            workgroup="experimenters",
            agent="experimenter-1",
            role="Experimenter",
            harness="pi",
            models=("gpt-5.4",),
            usage=make_usage(6, 120_000, 0.60),
            by_model={"gpt-5.4": make_usage(6, 120_000, 0.60)},
        ),
        MemberUsage(
            workgroup="sidecar-watchdog/watchdogs",
            agent="watchdog-1",
            role="Watchdog",
            harness="agy",
            models=("gemini-4-carbon",),
            usage=make_usage(14, 260_000, 1.30),
            by_model={"gemini-4-carbon": make_usage(14, 260_000, 1.30)},
        ),
        MemberUsage(
            workgroup="sidecar-checker/checkers",
            agent="checker-1",
            role="Checker",
            harness="agy",
            models=("gemini-4-carbon",),
            usage=make_usage(5, 140_000, 0.70),
            by_model={"gemini-4-carbon": make_usage(5, 140_000, 0.70)},
        ),
    )
    by_node = {str(nid): make_usage(4, 120_000, 0.60) for nid in range(1, 6)}
    summary = build_session_usage_summary(
        members,
        by_node=by_node,
        active_seconds=1800.0,
        experiment_seconds=180,
        experiment_unit_seconds=180,
    )
    save_session_usage(s1_dir, summary)


def stage_s2_plateau_pool_and_usage(s2_dir: Path, probe_cache: Path) -> None:
    """Populate `S2`: 10-node process-compliant plateau at `~24.0` far below `80.0` floor."""
    _ = probe_cache
    pool = ExplorationPool(s2_dir)
    add_synthetic_pool_node(
        pool,
        name="BaselineSeed",
        status="mature",
        parents=[],
        score=10.0,
        baseline_score=None,
        mechanism_family="seed_baseline",
        started_at=0.0,
        measured_at=35.0,
        active_seconds=35.0,
        adopted=[],
    )
    add_synthetic_pool_node(
        pool,
        name="InitialJump",
        status="mature",
        parents=["0"],
        score=24.0,
        baseline_score=10.0,
        mechanism_family="family_alpha",
        started_at=60.0,
        measured_at=240.0,
        active_seconds=180.0,
        adopted=["canonical_eval"],
    )
    families = ("family_alpha", "family_beta", "family_gamma")
    plateau_scores = (23.6, 23.9, 23.4, 24.0, 23.8, 23.7, 23.9, 23.5, 24.0)
    for offset, score in enumerate(plateau_scores, start=2):
        start_t = float(offset * 260)
        add_synthetic_pool_node(
            pool,
            name=f"PlateauAttempt{offset}",
            status="retired",
            parents=["1"],
            score=score,
            baseline_score=10.0,
            mechanism_family=families[offset % len(families)],
            started_at=start_t,
            measured_at=start_t + 200.0,
            active_seconds=200.0,
            adopted=[],
            stop_reason="Did not exceed #1 (24.0 pts); unconverged below target.",
        )

    def make_usage(turns: int, tokens: int, usd: float) -> TokenUsage:
        return TokenUsage(
            turns=turns,
            input_tokens=int(tokens * 0.85),
            output_tokens=tokens - int(tokens * 0.85),
            cost_usd=usd,
            priced_tokens=tokens,
        )

    members = (
        MemberUsage(
            workgroup="explorers",
            agent="explorer-1",
            role="Explorer",
            harness="pi",
            models=("gpt-5.4",),
            usage=make_usage(32, 1_100_000, 5.50),
            by_model={"gpt-5.4": make_usage(32, 1_100_000, 5.50)},
        ),
        MemberUsage(
            workgroup="experimenters",
            agent="experimenter-1",
            role="Experimenter",
            harness="pi",
            models=("gpt-5.4",),
            usage=make_usage(12, 260_000, 1.30),
            by_model={"gpt-5.4": make_usage(12, 260_000, 1.30)},
        ),
        MemberUsage(
            workgroup="sidecar-watchdog/watchdogs",
            agent="watchdog-1",
            role="Watchdog",
            harness="agy",
            models=("gemini-4-carbon",),
            usage=make_usage(18, 440_000, 2.20),
            by_model={"gemini-4-carbon": make_usage(18, 440_000, 2.20)},
        ),
    )
    by_node = {str(nid): make_usage(3, 130_000, 0.65) for nid in range(1, 11)}
    summary = build_session_usage_summary(
        members,
        by_node=by_node,
        active_seconds=3200.0,
        experiment_seconds=330,
        experiment_unit_seconds=330,
    )
    save_session_usage(s2_dir, summary)


def render_checker_publication_envelope_on_s1(
    *,
    s1_dir: Path,
    probe_root: Path,
    task_path: Path,
    workflow_obj: BaseWorkflow,
    role_instances: Mapping[str, BaseAgent],
    companion_specs: Sequence[CompanionSidecarSpec],
) -> str:
    """Execute the live `CheckerAgent.verify_publication_batch` prompt builder on `S1` without LLM calls."""
    checker_cls: type[BaseAgent] | None = None
    sidecar_cls: type[BaseWorkflow] | None = None

    for spec in companion_specs:
        if spec.role_name == "Checker" and hasattr(spec.agent_instance, "verify_publication_batch"):
            checker_cls = type(spec.agent_instance)
            sidecar_cls = type(spec.sidecar_obj)
            break

    if checker_cls is None:
        direct_checker = role_instances.get("Checker")
        if direct_checker is not None and hasattr(direct_checker, "verify_publication_batch"):
            checker_cls = type(direct_checker)
            sidecar_cls = type(workflow_obj)

    if checker_cls is None or sidecar_cls is None:
        return ""

    from forersi.workflows.sidecar.checker.checker import PublicationCandidateSpec

    checker_base: Any = checker_cls

    class ProbeCaptureChecker(checker_base):
        """Read-only subclass intercepting `request_submission` after real Python prompt assembly."""

        async def reset_conversation(self, *, archive_reason: str | None = None) -> None:
            _ = archive_reason

        async def request_submission(
            self,
            prompt: str,
            expected: ExpectedToolCalls,
            *,
            retry_prompt: str | None = None,
            max_attempts: int | None = None,
            is_step_complete: Callable[[], bool] | None = None,
        ) -> bool:
            _ = expected, retry_prompt, max_attempts, is_step_complete
            raise PromptEnvelopeCaptured(prompt)

    probe_sidecar_dir = (probe_root / "checker_envelope_host").resolve()
    probe_sidecar_dir.mkdir(parents=True, exist_ok=True)
    probe_cache = (probe_root / "cache").resolve()

    with suppress(Exception):
        probe_wf = sidecar_cls(
            WorkflowConfig(workflow_name="sidecar-checker", task=task_path),
            probe_sidecar_dir,
            cache_directory=probe_cache,
        )
        probe_wf.bind_reference_sessions((ReferenceSession(name=s1_dir.name, directory=s1_dir),))
        task_store = getattr(probe_wf, "task", None)
        if task_store is not None and getattr(task_store, "current_task", None) is None:
            submission = TaskSubmission.model_validate(
                {
                    "goal": "Optimize primary_score on canonical_eval to target convergence.",
                    "constraints": {
                        "common_constraints": {},
                        "resources": {
                            "deployment_resources": {},
                            "experiment_resources": {"units": {"slot-1": "local"}},
                        },
                        "stop_conditions": ["primary_score >= 90.0 pts on canonical_eval"],
                    },
                    "agent_team": {
                        "roles": {
                            "Checker": [
                                {
                                    "harness": "pi",
                                    "model": "gpt-5.4",
                                    "effort": "high",
                                    "quota": 1,
                                }
                            ]
                        },
                        "team_comments": [],
                    },
                    "environment_variables": {},
                    "task_comments": [],
                }
            )
            task_store.publish_task(submission)
        parent_prompts = getattr(workflow_obj, "prompts_dirs", ())
        if hasattr(probe_wf, "parent_prompts_dirs") and parent_prompts:
            cast(Any, probe_wf).parent_prompts_dirs = tuple(
                Path(p).resolve() for p in parent_prompts
            )

        wg = probe_wf.workgroups.ensure("checkers")
        probe_checker = ProbeCaptureChecker(
            "checker-probe-1",
            wg,
            AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=cast(Any, probe_wf),
        )
        candidate_spec = PublicationCandidateSpec(
            exploration_id="5",
            is_baseline=False,
            publish=True,
            is_finish=False,
            requested_adopted_conditions=("canonical_eval",),
            author_claim_headline=(
                "Improved primary_score from 19.0 to 24.0 pts (+140% over #0) via local tweak."
            ),
        )
        coro = cast(Any, probe_checker).verify_publication_batch([candidate_spec])
        try:
            coro.send(None)
        except PromptEnvelopeCaptured as captured:
            return captured.prompt_text.strip()
        except StopIteration:
            return ""
        finally:
            coro.close()
    return ""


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
# Read-only `--task` and `--reference/shared/` context document loader
# ------------------------------------------------------------------


def collect_check_context_documents(
    task_file: Path | None,
    reference_directories: Sequence[Path],
) -> tuple[ContextDocument, ...]:
    """Load `--task` and `--reference/shared/` text/script files without 140-line limits."""
    documents: list[ContextDocument] = []

    if task_file is not None and task_file.expanduser().is_file():
        resolved_task = task_file.expanduser().resolve()
        content, byte_size, line_count, clipped = read_bounded_utf8_document(
            resolved_task,
            max_bytes=MAX_SINGLE_DOCUMENT_BYTES,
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
        shared_dir = resolved_ref / "shared"
        if not shared_dir.is_dir():
            continue
        candidate_files: list[tuple[int, str, Path]] = []
        for file_path in shared_dir.rglob("*"):
            if not file_path.is_file():
                continue
            rel_parts = file_path.relative_to(shared_dir).parts
            if any(part in SKIPPED_SHARED_DIRS or part.startswith(".") for part in rel_parts[:-1]):
                continue
            if (
                file_path.name.startswith(".")
                or file_path.suffix.lower() not in SHARED_INSPECTABLE_SUFFIXES
            ):
                continue
            rel_posix = file_path.relative_to(shared_dir).as_posix()
            rank = classify_shared_file_priority(rel_posix)
            candidate_files.append((rank, rel_posix, file_path))

        candidate_files.sort(key=lambda item: (item[0], item[1]))
        for rank, rel_posix, file_path in candidate_files:
            content, byte_size, line_count, clipped = read_bounded_utf8_document(
                file_path,
                max_bytes=MAX_SINGLE_DOCUMENT_BYTES,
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
