# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative `MAINTAIN_STATE_GRAPH`, blind telemetry header, orphan scan, and slice-relay briefing."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from contextlib import suppress
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from forersi.utils.prompt_renderer import format_human_list
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.hygiene import EXCLUDED_WALK_DIRECTORIES
from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec
from forersi.workflow_runtimes.telemetry_header import build_zero_prose_telemetry_header
from forersi.workflow_runtimes.turn1_briefing import (
    TURN1_DISK_VERIFICATION_CONTRACT,
    Turn1Briefing,
    VerifiedFact,
)
from forersi.workflow_runtimes.working_register import (
    match_sensitive_principle_paths,
    working_register_path,
)
from forersi.workflows.rsi.change_ledger import run_git_query

from .tools import PlannedMaintenanceSlice

if TYPE_CHECKING:
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "MAINTAIN_STATE_GRAPH",
    "MaintainStep",
    "build_maintain_blind_check_header",
    "build_slice_relay_turn1_briefing",
    "load_planned_slices",
    "scan_orphan_new_files",
]


class MaintainStep(StrEnum):
    """Explicit small-step cognitive states for Infrastructure-layer `ForersiMaintainWorkflow`."""

    SCOPE_AND_DESIGN = "scope_and_design"
    IMPLEMENT_SLICE_AND_VERIFY = "implement_slice_and_verify"
    SETTLE_TURN = "settle_turn"
    BLIND_CHECK = "blind_check"


MAINTAIN_STATE_GRAPH: StateGraph[MaintainStep] = StateGraph(
    "forersi-maintain/maintainer",
    (
        StepSpec(
            state=MaintainStep.SCOPE_AND_DESIGN,
            purpose=(
                "Audit real causality & maintenance liability, study external primary sources, "
                "hedge routes bidirectionally, and freeze PlannedMaintenanceSlice items."
            ),
            template="maintainer/scope_and_design.j2",
            exit_tools=frozenset({"submit_scope_and_design_plan"}),
            allowed_next=frozenset(
                {
                    MaintainStep.IMPLEMENT_SLICE_AND_VERIFY,
                    MaintainStep.SETTLE_TURN,
                }
            ),
        ),
        StepSpec(
            state=MaintainStep.IMPLEMENT_SLICE_AND_VERIFY,
            purpose=(
                "Implement frozen slices in isolated Git worktree with <=800-line full reads and "
                "<3s probes; host automatically relays onto a fresh session at clean boundaries."
            ),
            template="maintainer/implement_slice.j2",
            exit_tools=frozenset({"submit_slice_execution"}),
            allowed_next=frozenset(
                {
                    MaintainStep.IMPLEMENT_SLICE_AND_VERIFY,
                    MaintainStep.SETTLE_TURN,
                }
            ),
        ),
        StepSpec(
            state=MaintainStep.SETTLE_TURN,
            purpose="Settle cycle via promote_candidate, continue_iteration, retire_candidate, or finish.",
            template="maintainer/decide_turn.j2",
            exit_tools=frozenset({"submit_maintenance_turn"}),
            allowed_next=frozenset(
                {
                    MaintainStep.SCOPE_AND_DESIGN,
                    MaintainStep.BLIND_CHECK,
                }
            ),
        ),
        StepSpec(
            state=MaintainStep.BLIND_CHECK,
            purpose="2-pass fresh cross-family blind Checker audit with Zero-Prose Telemetry Header.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset({MaintainStep.SCOPE_AND_DESIGN}),
        ),
    ),
    reset_origins=frozenset({MaintainStep.SCOPE_AND_DESIGN}),
)


def scan_orphan_new_files(worktree_base: Path, *, git_base: str | None = None) -> list[str]:
    """Return newly added Python modules under `worktree_base` with zero external callers or imports."""
    resolved = worktree_base.expanduser().resolve()
    if not resolved.is_dir() or not (resolved / ".git").exists():
        return []

    revision = (git_base or "HEAD").strip() or "HEAD"
    added = run_git_query(
        resolved,
        ["diff", "--name-only", "--diff-filter=A", revision],
    ).splitlines()
    untracked = run_git_query(
        resolved,
        ["ls-files", "--others", "--exclude-standard"],
    ).splitlines()

    candidate_set: set[str] = set()
    for raw_rel in (*added, *untracked):
        cleaned = raw_rel.strip().replace("\\", "/")
        if (
            cleaned.endswith(".py")
            and not cleaned.startswith("tests/")
            and Path(cleaned).name != "__init__.py"
        ):
            candidate_set.add(cleaned)
    candidate_rels = sorted(candidate_set)
    if not candidate_rels:
        return []

    corpus: list[tuple[str, str]] = []
    for root in (resolved / "src", resolved / "scripts", resolved / "tests"):
        if not root.is_dir():
            continue
        for py_file in root.rglob("*.py"):
            rel_parts = py_file.relative_to(resolved).parts
            if any(part in EXCLUDED_WALK_DIRECTORIES for part in rel_parts):
                continue
            with suppress(OSError, UnicodeDecodeError):
                corpus.append(
                    (
                        py_file.relative_to(resolved).as_posix(),
                        py_file.read_text(encoding="utf-8"),
                    )
                )

    orphans: list[str] = []
    for rel_path in candidate_rels:
        stem = Path(rel_path).stem
        if len(stem) < 3:
            continue
        has_caller = any(
            peer_path != rel_path
            and stem in source_text
            and is_symbol_imported_or_referenced(source_text, stem)
            for peer_path, source_text in corpus
        )
        if not has_caller:
            orphans.append(rel_path)
    return orphans


def build_maintain_blind_check_header(
    workflow: ForersiMaintainWorkflow,
    *,
    change_ledger_headline: str,
    candidate: ExplorationItem | None,
    orphan_new_files: Sequence[str],
) -> str:
    """Build Pass-1 first-screen `Zero-Prose Telemetry Header` plus slice and orphan-file ledgers."""
    candidate_ids = (
        [candidate.exploration_id] if candidate is not None and candidate.exploration_id else ()
    )
    base_header = build_zero_prose_telemetry_header(
        workflow.session_directory,
        candidate_ids=candidate_ids,
    )
    planned = load_planned_slices(workflow)
    completed = set(workflow.checkpoint.completed_slice_ids)
    remaining = [item.slice_id for item in planned if item.slice_id not in completed]
    ext_refs = workflow.checkpoint.external_primary_references
    refs_suffix = f" ({', '.join(ext_refs[:4])})" if ext_refs else ""
    orphan_summary = (
        format_human_list(orphan_new_files, empty="none", code=True) if orphan_new_files else "none"
    )
    completed_txt = format_human_list(sorted(completed), empty="none", code=True)
    remaining_txt = format_human_list(remaining, empty="none", code=True)
    return "\n".join(
        [
            base_header,
            "",
            "Worktree diff, slice progress, and orphan-module check on disk:",
            f"- {change_ledger_headline}",
            (
                f"- Frozen slices: {len(completed)}/{len(planned)} completed "
                f"(done: {completed_txt}; remaining: {remaining_txt})."
            ),
            f"- External primary references recorded: {len(ext_refs)}{refs_suffix}.",
            f"- Read-only prototype path: `{workflow.checkpoint.readonly_prototype_path or 'none'}`.",
            f"- Newly added Python files with zero external callers: {orphan_summary}.",
        ]
    )


def build_slice_relay_turn1_briefing(
    workflow: ForersiMaintainWorkflow,
    *,
    candidate_id: str,
    worktree_path: Path,
    summary_of_evidence: str,
) -> Turn1Briefing:
    """Build a 4-section clean-boundary `Turn1Briefing` (zero code recipes) for same-worktree relay."""
    planned = load_planned_slices(workflow)
    completed_set = set(workflow.checkpoint.completed_slice_ids)
    facts: list[VerifiedFact] = [
        VerifiedFact(
            source=str(worktree_path),
            fact=f"Preserved active candidate `#{candidate_id}` Git worktree with completed slice edits intact.",
        ),
    ]
    register_file = working_register_path(workflow.session_directory)
    if register_file.is_file():
        facts.append(
            VerifiedFact(
                source=str(register_file),
                fact=(
                    "Authoritative non-compressed live working register (appended intact in full "
                    "below this briefing so zero active obligations or constraints are truncated)."
                ),
            )
        )
    intent_file = (workflow.shared_directory / "operator_intent.md").resolve()
    if intent_file.is_file():
        facts.append(
            VerifiedFact(
                source=str(intent_file),
                fact="Complete original user charter, steering updates, and unmet acceptance targets (`shared/operator_intent.md`).",
            )
        )
    if summary_of_evidence.strip():
        facts.append(
            VerifiedFact(
                source=str(worktree_path),
                fact=f"Latest verified slice evidence & remaining state: {summary_of_evidence.strip()}",
            )
        )
    plan_file = (
        workflow.workflow_runtime_directory / f"plan_cycle_{workflow.checkpoint.review_number}.json"
    )
    if plan_file.is_file():
        facts.append(
            VerifiedFact(
                source=str(plan_file),
                fact="Frozen Stage-1 ScopeAndDesignPlan and slice checklist on disk.",
            )
        )
    all_target_modules: list[str] = []
    for item in planned:
        all_target_modules.extend(item.target_modules)
        if item.slice_id in completed_set:
            facts.append(
                VerifiedFact(
                    source=", ".join(item.target_modules[:4]),
                    fact=f"Slice `{item.slice_id}` passed `<3s` probe `{item.fast_probe_command}`.",
                )
            )
    if workflow.checkpoint.readonly_prototype_path:
        facts.append(
            VerifiedFact(
                source=workflow.checkpoint.readonly_prototype_path,
                fact="Verified read-only prototype script.",
            )
        )
    for ref in workflow.checkpoint.external_primary_references[:6]:
        facts.append(VerifiedFact(source=ref, fact="External primary reference."))

    matched_standards = match_sensitive_principle_paths(
        planned_paths=all_target_modules,
        repository_root=worktree_path if (worktree_path / "docs").is_dir() else None,
        default_topics=("code_style", "code_review"),
    )
    principles = [
        "Proactively inspect firsthand raw content (complete target/caller source modules `<= 800` "
        "lines in parallel, `git log -S/-L`, and raw probe/process outputs rather than summaries "
        "or counters), re-read full primary principle and code/doc style files without waiting for "
        "external reminders, and explicitly state the governing principles aloud in your slice and "
        "settlement summaries.",
        "Stand on proven upstream specs, current official framework tutorials, and flagship open-source designs rather than reinventing "
        "rough wheels from memory; keep modules cohesive and single-owner with PEP 8 `_name` private internals paired with `__all__`, without shallow single-caller "
        "micro-helpers, compatibility shims, fallback stacks, or single-line code-golf "
        "compression, deleting superseded paths and trial remnants in one cut while preserving `git log` invariants and keeping bilingual docs in sync.",
        "Run `<3s` real-data capability probes (`fast_probe_command`) per slice to dissect actual "
        "output payloads and state transitions (never empty `import` smoke checks), add zero "
        "isolated unit tests or mocks to `tests/` (applying equal test subtraction), and run full "
        "`scripts/verify_local.py` once when all frozen slices finish.",
    ]
    if matched_standards:
        principles.append(
            "Re-read full primary standards matched for active slice surfaces and reconcile "
            "against live `git diff`: " + ", ".join(f"`{p}`" for p in matched_standards)
        )

    invariants = [
        (
            f"Remaining slice `{item.slice_id}` ({item.expected_net_direction}): "
            f"modules={item.target_modules} | probe=`{item.fast_probe_command}`"
        )
        for item in planned
        if item.slice_id not in completed_set
    ]
    invariants.append(TURN1_DISK_VERIFICATION_CONTRACT)
    invariants.append(
        "Complete all remaining frozen slices, subtract dead code and tests cleanly, and pass "
        "`uv run --no-sync python scripts/verify_local.py` once before `action='ready_to_settle'`."
    )
    return Turn1Briefing(
        kind="boundary",
        clarified_stage_goal=(
            f"Continue candidate `#{candidate_id}` from clean slice boundary "
            f"(`{summary_of_evidence.strip()}`) and finish remaining frozen slices "
            "without re-doing completed work."
        ),
        applicable_principles=tuple(principles),
        verified_code_and_env_facts=tuple(facts),
        invariants_and_acceptance=tuple(invariants),
    )


def load_planned_slices(workflow: ForersiMaintainWorkflow) -> list[PlannedMaintenanceSlice]:
    """Parse frozen `PlannedMaintenanceSlice` records stored in `workflow.checkpoint.planned_slices`."""
    slices: list[PlannedMaintenanceSlice] = []
    for raw in workflow.checkpoint.planned_slices:
        if isinstance(raw, dict):
            with suppress(ValidationError, ValueError, TypeError):
                slices.append(PlannedMaintenanceSlice.model_validate(raw))
    return slices


def is_symbol_imported_or_referenced(source_text: str, module_stem: str) -> bool:
    """Confirm `module_stem` is referenced by AST import/attribute/name in `source_text`."""
    with suppress(SyntaxError):
        tree = ast.parse(source_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                in_module = bool(node.module and module_stem in node.module.split("."))
                in_aliases = any(alias.name == module_stem for alias in node.names)
                if in_module or in_aliases:
                    return True
            elif isinstance(node, ast.Import):
                if any(module_stem in alias.name.split(".") for alias in node.names):
                    return True
            elif isinstance(node, ast.Name) and node.id == module_stem:
                return True
        return False
    return module_stem in source_text
