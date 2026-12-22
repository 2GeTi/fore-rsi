# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Data models and report formatters for `forersi check` static and source-mounted verification."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from forersi.config import user_state_dir
from forersi.utils.paths import write_private_text

__all__ = [
    "AsyncBlockingChain",
    "CadenceParameterFact",
    "CapacityBoundaryProfile",
    "CapacityBoundaryRow",
    "CapacityFindingKind",
    "ContextDocument",
    "ContinuousWindowByteProfile",
    "ConversationContinuityKind",
    "LatchClosureFinding",
    "LatchClosureStatus",
    "LifecycleEntrypoint",
    "LifecycleStage",
    "PillarGateStatus",
    "PillarVerdict",
    "PromptCallSiteBinding",
    "PromptCrossSection",
    "ReferenceRealitySnapshot",
    "RoleLifecycleSummary",
    "StateGraphSummary",
    "StateStepSummary",
    "WakeupSubscriptionFact",
    "WorkflowCheckBundle",
    "WorkflowCognitiveCheckResult",
    "format_check_seconds",
    "format_check_usd_cap",
    "format_static_check_report",
    "format_walkthrough_terminal_report",
    "parse_pillar_verdicts",
    "persist_workflow_check_report",
]

PillarGateStatus = Literal["READY", "RISK", "BLOCKED"]

ConversationContinuityKind = Literal[
    "continuous_with_watermark_rotation",
    "continuous_until_reset_origin",
    "continuous_session_resident",
    "per_invocation_blind_reset",
    "ephemeral_subagent",
    "unconditional_per_turn_reset",
]

LatchClosureStatus = Literal[
    "closed",
    "dead_unwritten_guard",
    "guarded_step_write_gap",
    "write_only",
]

CapacityFindingKind = Literal[
    "nominal",
    "mid_run_peer_collapse",
    "idle_starvation",
    "exceeds_configured_max",
]

_PILLAR_LINE_RE = re.compile(
    r"^\s*(?:[-*+]|\d+\.)?\s*(?:\*\*)?"
    r"Pillar\s+([123])(?:\s*\(([^)\n]{1,80})\))?"
    r"(?:\*\*)?\s*:\s*(?:\*\*)?(READY|RISK|BLOCKED)(?:\*\*)?"
    r"(?:\s*(?:—|--|-|:)\s*(.+))?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_PILLAR_TABLE_LABEL_RE = re.compile(
    r"(?:Pillar\s*([123])|第\s*([一二三123])\s*支柱)",
    re.IGNORECASE,
)
_PILLAR_CELL_STATUS_RE = re.compile(r"^(READY|RISK|BLOCKED)\b", re.IGNORECASE)
_ZH_NUM_MAP: dict[str, int] = {"一": 1, "二": 2, "三": 3, "1": 1, "2": 2, "3": 3}
_STATUS_SEVERITY: dict[PillarGateStatus, int] = {"READY": 0, "RISK": 1, "BLOCKED": 2}
_REPORT_SLUG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_DEFAULT_PILLAR_NAMES: dict[int, str] = {
    1: "Goal & Deliverable Integrity",
    2: "Concurrency, Pacing & Runtime Liveness",
    3: "Context, Handoff & Tool Contract Hygiene",
}


@dataclass(frozen=True, slots=True)
class StateStepSummary:
    """Static summary of one step inside a declarative `StateGraph` or companion turn gate."""

    state: str
    template: str
    purpose: str
    exit_tools: tuple[str, ...]
    allowed_next: tuple[str, ...]
    require_all_exit_tools: bool = False
    is_reset_origin: bool = False


@dataclass(frozen=True, slots=True)
class StateGraphSummary:
    """Static summary of a workflow's `StateGraph` or companion sidecar turn gate."""

    graph_name: str
    role_name: str
    reset_origins: tuple[str, ...]
    steps: tuple[StateStepSummary, ...]
    source_workflow: str = ""
    is_companion: bool = False


@dataclass(frozen=True, slots=True)
class PromptCallSiteBinding:
    """One traced Python `render_*_prompt` / `run_step` call site bound to a `.j2` template."""

    template_name: str
    role_name: str
    caller_qualname: str
    source_location: str
    step_name: str | None
    passed_keys: tuple[str, ...]
    literal_overrides: Mapping[str, Any]
    negated_latch_guards: Mapping[str, str]
    sticky_true_booleans: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ContinuousWindowByteProfile:
    """Turn 1..4 prompt byte profile for a continuous-window role template."""

    role_name: str
    template_name: str
    source_location: str
    continuity_kind: ConversationContinuityKind
    turn_bytes: tuple[int, int, int, int]
    repeated_static_bytes: int
    sticky_uncompacted_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LatchClosureFinding:
    """Read/write closure record for one boolean latch on a checkpoint, driver, or workflow."""

    owner_name: str
    field_name: str
    default_repr: str
    read_locations: tuple[str, ...]
    write_locations: tuple[str, ...]
    status: LatchClosureStatus
    detail: str


@dataclass(frozen=True, slots=True)
class CapacityBoundaryRow:
    """One finite-domain evaluation point of a concurrency slot-capacity pure function."""

    scenario: str
    inputs_repr: str
    active_slots: int
    finding_kind: CapacityFindingKind
    detail: str


@dataclass(frozen=True, slots=True)
class CapacityBoundaryProfile:
    """Finite-domain boundary valuation summary for one workflow concurrency capacity function."""

    function_name: str
    source_location: str
    rows: tuple[CapacityBoundaryRow, ...]


@dataclass(frozen=True, slots=True)
class AsyncBlockingChain:
    """Reachable synchronous blocking sink from an `async def` without `asyncio.to_thread`."""

    entry_async_fn: str
    entry_location: str
    sink_call: str
    sink_location: str
    call_chain: tuple[str, ...]
    loop_amplified: bool
    severity: Literal["violation", "advisory"]


LifecycleStage = Literal[
    "1_cold_start_bootstrap",
    "2_steady_state_dispatch",
    "3_convergence_and_oversight",
    "4_resume_and_recovery",
    "5_coupled_boundary",
]


@dataclass(frozen=True, slots=True)
class LifecycleEntrypoint:
    """Mounted Python entrypoint mapped to one of the 5 lifecycle walkthrough stages."""

    stage: LifecycleStage
    qualname: str
    mounted_location: str
    summary: str


@dataclass(frozen=True, slots=True)
class PromptCrossSection:
    """100% unfolded rendered prompt view bound to real call-site overrides."""

    role_name: str
    template_name: str
    variant_label: str
    step_name: str | None
    expected_tools: tuple[str, ...]
    rendered_text: str
    call_site_location: str | None = None


@dataclass(frozen=True, slots=True)
class ContextDocument:
    """Operator `--task` or `--reference` file mounted into Tab 3 and `readonly_mount/`."""

    category: Literal["task", "reference"]
    title: str
    path: Path
    content: str
    byte_size: int
    line_count: int
    clipped: bool = False
    priority_rank: int = 5


@dataclass(frozen=True, slots=True)
class CadenceParameterFact:
    """Numeric cadence or rotation threshold extracted from a workflow Pydantic config model."""

    owner_model: str
    field_name: str
    default_repr: str
    constraints_repr: str
    source_location: str


@dataclass(frozen=True, slots=True)
class RoleLifecycleSummary:
    """Static conversation continuity and cadence profile for one role loop."""

    controller_id: str
    scope_name: str
    role_name: str
    agent_class_name: str
    is_companion: bool
    continuity_kind: ConversationContinuityKind
    reset_call_sites: tuple[str, ...]
    rotation_call_sites: tuple[str, ...]
    concurrency_driver: str
    cadence_parameters: tuple[CadenceParameterFact, ...]


@dataclass(frozen=True, slots=True)
class WakeupSubscriptionFact:
    """One wakeup trigger condition extracted from a role controller's wait/monitor path."""

    controller_id: str
    signal_family: Literal[
        "lineage_retirement",
        "inflight_pulse",
        "peer_controller_event",
        "frontier_stall_streak",
        "periodic_timer",
        "lifecycle_or_stop",
    ]
    signal_detail: str
    effective_gate_expr: str
    source_location: str


@dataclass(frozen=True, slots=True)
class ReferenceRealitySnapshot:
    """Read-only `--reference` snapshot captured inside a temporary copy without touching original."""

    reference_dir: Path
    recorded_workflow: str | None = None
    has_lineage_db: bool = False
    total_nodes: int = 0
    mature_nodes: int = 0
    terminal_failures: int = 0
    in_progress_nodes: int = 0
    best_mature_node_id: str | None = None
    best_mature_primary_metric: str | None = None
    recent_retired_window_summary: str = ""
    shared_files: tuple[str, ...] = ()
    shared_python_syntax_errors: tuple[str, ...] = ()
    knowledge_entries_count: int = 0
    active_workflow_switch_target: str | None = None

    def format_markdown_block(self) -> str:
        """Render a concise factual summary for `INDEX.md` and TUI panels."""
        lines = [f"- Reference path: `{self.reference_dir}`"]
        if self.recorded_workflow:
            lines.append(f"- Recorded session workflow: `{self.recorded_workflow}`")
        if self.active_workflow_switch_target:
            lines.append(f"- Active `.workflow-switch`: `{self.active_workflow_switch_target}`")
        if self.has_lineage_db:
            lines.append(
                f"- Lineage SQLite (sandbox copy): `{self.total_nodes}` total (`{self.mature_nodes}` "
                f"mature, `{self.in_progress_nodes}` in-progress, `{self.terminal_failures}` failed)"
            )
            if self.best_mature_node_id:
                m_note = (
                    f" ({self.best_mature_primary_metric})"
                    if self.best_mature_primary_metric
                    else ""
                )
                lines.append(f"- Frontier mature node: `{self.best_mature_node_id}`{m_note}")
            if self.recent_retired_window_summary:
                lines.append(f"- Recent retired window: {self.recent_retired_window_summary}")
        else:
            lines.append("- Lineage SQLite: none (`lineage.sqlite3` absent)")
        lines.append(
            f"- `shared/` files: `{len(self.shared_files)}` | "
            f"`knowledge_base/` entries: `{self.knowledge_entries_count}`"
        )
        if self.shared_python_syntax_errors:
            for err in self.shared_python_syntax_errors:
                lines.append(f"- `shared/*.py` syntax error: {err}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class PillarVerdict:
    """Structured `READY / RISK / BLOCKED` gate outcome for one walkthrough pillar."""

    number: int
    label: str
    status: PillarGateStatus
    summary: str

    @property
    def passed(self) -> bool:
        return self.status == "READY"

    @property
    def pillar(self) -> str:
        return f"Pillar {self.number} ({self.label})"


@dataclass(frozen=True, slots=True)
class WorkflowCheckBundle:
    """Complete zero-token static & cross-section bundle produced by Layer 1."""

    workflow_spec: str
    workflow_name: str
    package_dir: Path | None
    inherited_package_dirs: tuple[Path, ...]
    runtime_dep_files: tuple[Path, ...]
    companion_workflows: tuple[str, ...]
    companion_package_dirs: Mapping[str, Path]
    templates_checked: int
    branches_checked: int
    mcp_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]]
    state_graphs: tuple[StateGraphSummary, ...]
    call_site_bindings: tuple[PromptCallSiteBinding, ...]
    window_byte_profiles: tuple[ContinuousWindowByteProfile, ...]
    latch_findings: tuple[LatchClosureFinding, ...]
    capacity_profiles: tuple[CapacityBoundaryProfile, ...]
    async_blocking_chains: tuple[AsyncBlockingChain, ...]
    lifecycle_entrypoints: tuple[LifecycleEntrypoint, ...]
    cross_sections: tuple[PromptCrossSection, ...]
    violations: tuple[str, ...]
    advisories: tuple[str, ...] = ()
    coupled_inner_bundle: WorkflowCheckBundle | None = None
    reference_snapshot: ReferenceRealitySnapshot | None = None
    task_text: str | None = None
    task_path: Path | None = None
    context_documents: tuple[ContextDocument, ...] = ()
    role_lifecycles: tuple[RoleLifecycleSummary, ...] = ()
    wakeup_subscriptions: tuple[WakeupSubscriptionFact, ...] = ()
    navigation_index_markdown: str = ""
    prompt_growth_markdown: str = ""

    @property
    def mcp_tools_checked(self) -> int:
        """Total registered FastMCP tools verified across roles of this workflow."""
        return sum(len(tools) for tools in self.mcp_schemas.values())

    def format_static_report(self) -> str:
        """Format the Layer-1 zero-token static check summary for CLI output."""
        return format_static_check_report(self)


def _clean_md_cell(raw_cell: str) -> str:
    return raw_cell.strip().strip("*`_").strip()


def _to_gate_status(raw: str) -> PillarGateStatus:
    up = raw.upper()
    if up == "READY":
        return "READY"
    if up == "RISK":
        return "RISK"
    return "BLOCKED"


def parse_pillar_verdicts(markdown_text: str) -> tuple[PillarVerdict, ...]:
    """Extract `Pillar 1..3: READY | RISK | BLOCKED` from Markdown gate tables or bullet matrices."""
    if not markdown_text:
        return ()
    by_number: dict[int, PillarVerdict] = {}

    def _record(num: int, label: str, status: PillarGateStatus, summary: str) -> None:
        cand = PillarVerdict(number=num, label=label, status=status, summary=summary)
        prev = by_number.get(num)
        if prev is None or _STATUS_SEVERITY[status] > _STATUS_SEVERITY[prev.status]:
            by_number[num] = cand

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [_clean_md_cell(c) for c in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        m_lbl = _PILLAR_TABLE_LABEL_RE.search(cells[0])
        if m_lbl is None:
            continue
        num = int(m_lbl.group(1)) if m_lbl.group(1) else _ZH_NUM_MAP[m_lbl.group(2)]
        paren = re.search(r"\(([^)]{1,80})\)", cells[0])
        label = paren.group(1).strip() if paren else _DEFAULT_PILLAR_NAMES[num]
        for idx, cell in enumerate(cells[1:], start=1):
            m_st = _PILLAR_CELL_STATUS_RE.match(cell)
            if m_st is not None:
                reason = cells[idx + 1] if idx + 1 < len(cells) else ""
                _record(num, label, _to_gate_status(m_st.group(1)), reason)
                break

    for match in _PILLAR_LINE_RE.finditer(markdown_text):
        num = int(match.group(1))
        label = (match.group(2) or "").strip() or _DEFAULT_PILLAR_NAMES[num]
        _record(num, label, _to_gate_status(match.group(3)), (match.group(4) or "").strip())

    return tuple(by_number[idx] for idx in sorted(by_number))


@dataclass(frozen=True, slots=True)
class WorkflowCognitiveCheckResult:
    """Result of the Layer-2 read-only source-mounted three-pillar walkthrough."""

    harness: str
    model: str | None
    output: str
    input_tokens: int = 0
    output_tokens: int = 0
    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    is_priced: bool = True
    elapsed_seconds: float = 0.0
    pillar_verdicts: tuple[PillarVerdict, ...] = ()
    citation_errors: tuple[str, ...] = ()
    completed_rounds: int = 1
    budget_stopped: bool = False
    budget_usd: float | None = None
    report_path: Path | None = None

    @property
    def has_complete_verdict_matrix(self) -> bool:
        return {item.number for item in self.pillar_verdicts} == {1, 2, 3}

    @property
    def blocked_pillars(self) -> tuple[PillarVerdict, ...]:
        return tuple(item for item in self.pillar_verdicts if item.status == "BLOCKED")

    @property
    def risk_pillars(self) -> tuple[PillarVerdict, ...]:
        return tuple(item for item in self.pillar_verdicts if item.status == "RISK")

    @property
    def overall_status(self) -> PillarGateStatus:
        """Compute aggregate `READY / RISK / BLOCKED` gate status."""
        if (
            self.budget_stopped
            or self.citation_errors
            or not self.has_complete_verdict_matrix
            or self.blocked_pillars
        ):
            return "BLOCKED"
        return "RISK" if self.risk_pillars else "READY"

    @property
    def has_blockers(self) -> bool:
        return self.overall_status == "BLOCKED"

    @property
    def fails_gate(self) -> bool:
        """Return `True` unless all three pillars passed cleanly with `READY`."""
        return self.overall_status != "READY"

    def exit_code(self, *, allow_risk: bool = False) -> int:
        """Map `READY -> 0`, `RISK -> 3` (`0` with `--allow-risk`), `BLOCKED -> 1`."""
        status = self.overall_status
        if status == "READY":
            return 0
        if status == "RISK":
            return 0 if allow_risk else 3
        return 1

    def format_budget_pair(self) -> tuple[str, str]:
        spent = f"${self.cost_usd:.4f}" if self.is_priced else f"~${self.cost_usd:.4f}"
        cap = (
            format_check_usd_cap(self.budget_usd)
            if self.budget_usd is not None
            else "configured cap"
        )
        return spent, cap

    def format_usage_summary(self) -> str:
        model_label = self.model or "default"
        cost_prefix = "$" if self.is_priced else "~$"
        cost_str = (
            f"{self.cost_usd:.2f}"
            if round(self.cost_usd, 2) == round(self.cost_usd, 4)
            else f"{self.cost_usd:.4f}".rstrip("0").rstrip(".")
        )
        cost_part = f"  {cost_prefix}{cost_str}" if self.cost_usd > 0 else ""
        budget_part = "  [budget cap reached]" if self.budget_stopped else ""
        return (
            f"{self.harness} ({model_label})  {self.elapsed_seconds:.1f}s  "
            f"in={self.input_tokens:,} out={self.output_tokens:,}{cost_part}{budget_part}"
        )

    def format_verdict_line(self) -> str:
        if self.budget_stopped:
            spent, cap = self.format_budget_pair()
            return (
                f"Workflow pre-flight check BLOCKED (budget cap): spent {spent} > {cap} "
                "before the three-pillar verdict matrix could be completed."
            )
        if self.citation_errors:
            return (
                f"Workflow pre-flight check BLOCKED ({len(self.citation_errors)} unverified source "
                f"citation(s)): {self.citation_errors[0]}"
            )
        if not self.has_complete_verdict_matrix:
            return "Workflow pre-flight check INCOMPLETE (BLOCKED): output omitted `Pillar 1..3: READY|RISK|BLOCKED`."
        if self.blocked_pillars:
            names = ", ".join(f"Pillar {item.number}" for item in self.blocked_pillars)
            return f"Workflow pre-flight check BLOCKED (blocked pillars: {names})"
        if self.risk_pillars:
            names = ", ".join(f"Pillar {item.number}" for item in self.risk_pillars)
            return (
                f"Workflow pre-flight check RISK (risk pillars: {names}; "
                "exit code 3, pass `--allow-risk` to proceed)"
            )
        return "Workflow pre-flight check READY (all 3 pillars READY)"


def format_check_seconds(seconds: float) -> str:
    return f"{seconds:g}" if math.isfinite(seconds) else str(seconds)


def format_check_usd_cap(amount_usd: float) -> str:
    if not math.isfinite(amount_usd):
        return f"${amount_usd}"
    formatted = f"{amount_usd:.4f}".rstrip("0").rstrip(".")
    if "." not in formatted:
        formatted = f"{formatted}.00"
    elif len(formatted.split(".", 1)[1]) == 1:
        formatted = f"{formatted}0"
    return f"${formatted}"


def persist_workflow_check_report(
    *,
    bundle: WorkflowCheckBundle,
    result: WorkflowCognitiveCheckResult,
    report_dir: Path | None = None,
) -> Path | None:
    """Persist the check report under `user_state_dir() / 'check-reports'` (zero touch on `--output-dir`)."""
    target_dir = report_dir or (user_state_dir() / "check-reports")
    slug = _REPORT_SLUG_SANITIZE_RE.sub("-", bundle.workflow_name).strip("-") or "workflow"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    report_path = target_dir / f"{stamp}-{slug}.md"
    if report_path.exists():
        report_path = target_dir / f"{stamp}-{slug}-{datetime.now(UTC).microsecond:06d}.md"
    static_text = format_static_check_report(bundle)
    walkthrough_text = format_walkthrough_terminal_report(result)
    full_body = (
        f"# ForeRSI Check Report: {bundle.workflow_name} (`{bundle.workflow_spec}`)\n\n"
        f"```text\n{static_text}\n```\n{walkthrough_text}\n"
    )
    with suppress(OSError):
        write_private_text(report_path, full_body)
        return report_path
    return None


def format_static_check_report(bundle: WorkflowCheckBundle) -> str:
    """Format the Layer-1 zero-token static check summary for CLI output."""
    status = "FAILED" if bundle.violations else "PASSED"
    total_tools = bundle.mcp_tools_checked
    sidecars = ", ".join(bundle.companion_workflows) if bundle.companion_workflows else "none"
    lines = [
        f"Workflow static contract check {status}: {bundle.workflow_name} ({bundle.workflow_spec})",
        f"Package: {bundle.package_dir or '(dynamic)'} | Companion sidecars: {sidecars}",
        (
            f"Templates verified: {bundle.templates_checked} "
            f"({bundle.branches_checked} conditional branches) | "
            f"MCP tools verified: {total_tools} | "
            f"Cross-sections rendered: {len(bundle.cross_sections)}"
        ),
        (
            f"Static compiler probes: {len(bundle.call_site_bindings)} call-site bindings | "
            f"{len(bundle.latch_findings)} state latches | "
            f"{len(bundle.capacity_profiles)} capacity functions | "
            f"{len(bundle.role_lifecycles)} role loops "
            f"({len(bundle.wakeup_subscriptions)} wakeup triggers)"
        ),
    ]
    if bundle.coupled_inner_bundle is not None:
        inner = bundle.coupled_inner_bundle
        lines.append(
            f"Coupled inner workflow: {inner.workflow_name} "
            f"({inner.templates_checked} templates, {inner.mcp_tools_checked} MCP tools, "
            f"{len(inner.cross_sections)} cross-sections)"
        )
    if bundle.reference_snapshot is not None:
        snap = bundle.reference_snapshot
        lines.append(
            f"Reference snapshots (zero-touch sandbox copy): {snap.reference_dir.name} "
            f"({snap.total_nodes} nodes, {snap.mature_nodes} mature, "
            f"{len(snap.shared_files)} shared, {snap.knowledge_entries_count} KB)"
        )
    if bundle.advisories:
        lines.append(f"Static advisories ({len(bundle.advisories)}):")
        for idx, adv in enumerate(bundle.advisories, start=1):
            lines.append(f"  {idx}. {adv}")
    if bundle.violations:
        lines.append("Violations:")
        for idx, item in enumerate(bundle.violations, start=1):
            lines.append(f"  {idx}. {item}")
    return "\n".join(lines)


def format_walkthrough_terminal_report(
    result: WorkflowCognitiveCheckResult,
) -> str:
    """Format the Layer-2 walkthrough report with top-and-bottom verdict lines for `--detach`."""
    verdict_line = result.format_verdict_line()
    parts = [
        "",
        verdict_line,
        f"Source-mounted three-pillar walkthrough [{result.format_usage_summary()}]:",
    ]
    if result.report_path is not None:
        parts.append(f"Full report: {result.report_path}")
    parts.extend(("", result.output, ""))
    closing = f"forersi check result: {verdict_line}"
    if result.report_path is not None:
        closing += f" | Full report: {result.report_path}"
    parts.append(closing)
    return "\n".join(parts)
