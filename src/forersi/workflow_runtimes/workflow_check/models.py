# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Immutable data models and terminal report formatters for `forersi check`."""

from __future__ import annotations

import re
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from forersi.agent_runtimes.usage import format_token_count, format_usd
from forersi.config import user_state_dir
from forersi.utils.paths import write_private_text

__all__ = [
    "ArtifactDataflowEdge",
    "ArtifactValidationStrength",
    "CadenceParameterFact",
    "ContextDocument",
    "ConversationContinuityKind",
    "DataflowChannelKind",
    "PillarVerdict",
    "PillarVerdictStatus",
    "ReferenceRealitySnapshot",
    "RoleLifecycleSummary",
    "StateGraphSummary",
    "StateStepSummary",
    "WakeupSignalFamily",
    "WakeupSubscriptionFact",
    "WorkflowCheckBundle",
    "WorkflowCognitiveCheckResult",
    "format_check_seconds",
    "format_check_usd_cap",
    "format_role_controller_id",
    "format_static_check_report",
    "format_walkthrough_terminal_report",
    "parse_pillar_verdicts",
    "persist_workflow_check_report",
]

type PillarVerdictStatus = Literal["READY", "BLOCKED"]
_PILLAR_VERDICT_CELL_RE = re.compile(r"(READY|BLOCKED)")
_PILLAR_ROW_LABEL_RE = re.compile(r"pillar\s*[1-3]|第\s*[一二三1-3]\s*支柱", re.IGNORECASE)
_REPORT_SLUG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")


type ConversationContinuityKind = Literal[
    "continuous_watermark_rotated",
    "unconditional_per_turn_reset",
    "per_invocation_blind_reset",
    "conditional_fault_reset",
    "single_shot_or_unspecified",
]
type WakeupSignalFamily = Literal[
    "periodic_timer",
    "inflight_pulse",
    "pool_progress_delta",
    "peer_controller_event",
    "frontier_stall_streak",
    "lifecycle_or_stop",
]
type DataflowChannelKind = Literal[
    "shared_file",
    "pool_schema_field",
    "telemetry_projection",
    "validation_hook",
]
type ArtifactValidationStrength = Literal[
    "typed_schema_and_value_check",
    "file_existence_or_hash_only",
    "noop_default_hook",
    "unvalidated_optional",
]


@dataclass(frozen=True, slots=True)
class StateStepSummary:
    """Read-only summary of one declarative `StateGraph` state or companion turn gate."""

    state: str
    purpose: str
    template: str
    exit_tools: tuple[str, ...]
    allowed_next: tuple[str, ...]
    require_all_exit_tools: bool = False
    is_reset_origin: bool = False


@dataclass(frozen=True, slots=True)
class StateGraphSummary:
    """Read-only topology summary for one workflow `StateGraph` or companion sidecar gate."""

    graph_name: str
    role_name: str
    source_workflow: str
    reset_origins: tuple[str, ...]
    steps: tuple[StateStepSummary, ...]
    is_companion: bool = False


@dataclass(frozen=True, slots=True)
class ContextDocument:
    """Task specification or `--reference` shared file loaded for TUI and cognitive inspection."""

    category: str
    title: str
    path: Path
    content: str
    byte_size: int
    line_count: int
    clipped: bool = False
    priority_rank: int = 50


@dataclass(frozen=True, slots=True)
class CadenceParameterFact:
    """Timer, event-count, or watermark field metadata extracted from Checkpoint/Tool Pydantic models."""

    owner_model: str
    field_name: str
    default_repr: str
    constraints_repr: str
    description: str
    source_location: str


def format_role_controller_id(layer_label: str, workflow_name: str, role_name: str) -> str:
    """Build the canonical layer-qualified controller identifier shared by IR, prompts, and TUI."""
    clean_layer = layer_label.strip()
    if clean_layer:
        return f"[{clean_layer}] {workflow_name}::{role_name}"
    return f"{workflow_name}::{role_name}"


@dataclass(frozen=True, slots=True)
class RoleLifecycleSummary:
    """Python-level conversation continuity, preemption primitives, and slot scaling for one role."""

    layer_label: str
    workflow_name: str
    role_name: str
    continuity_kind: ConversationContinuityKind
    reset_call_sites: tuple[str, ...]
    rotation_call_sites: tuple[str, ...]
    preemption_primitives: tuple[str, ...]
    concurrency_driver: str
    cadence_parameters: tuple[CadenceParameterFact, ...]

    @property
    def controller_id(self) -> str:
        """Return the canonical controller identifier matching `WakeupSubscriptionFact.controller_id`."""
        return format_role_controller_id(self.layer_label, self.workflow_name, self.role_name)


@dataclass(frozen=True, slots=True)
class WakeupSubscriptionFact:
    """Deterministic wakeup trigger subscribed by a supervisory or worker driver loop."""

    controller_id: str
    signal_family: WakeupSignalFamily
    signal_detail: str
    effective_gate_expr: str
    source_location: str


@dataclass(frozen=True, slots=True)
class ArtifactDataflowEdge:
    """Cross-state Def-Use and validation strength summary for a shared file, field, or telemetry channel."""

    channel_name: str
    channel_kind: DataflowChannelKind
    producer_states: tuple[str, ...]
    validation_strength: ArtifactValidationStrength
    consumer_states: tuple[str, ...]
    omitted_gatekeepers: tuple[str, ...]
    evidence_locations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReferenceRealitySnapshot:
    """Zero-touch sandbox snapshot of a `--reference` session's lineage, landmarks, and files."""

    name: str
    source_directory: Path
    recorded_workflow_spec: str | None = None
    has_lineage_db: bool = False
    wal_replayed: bool = False
    total_nodes: int = 0
    mature_count: int = 0
    retired_count: int = 0
    exploring_count: int = 0
    failed_count: int = 0
    baseline_summary: str = ""
    frontier_summaries: tuple[str, ...] = ()
    landmark_summaries: tuple[str, ...] = ()
    falsified_summaries: tuple[str, ...] = ()
    shared_file_count: int = 0
    shared_total_bytes: int = 0
    kb_article_count: int = 0
    kb_total_bytes: int = 0

    def format_markdown(self) -> str:
        """Render a factual summary of the referenced session for Layer-2 inspection."""
        wf_note = (
            f", recorded workflow `{self.recorded_workflow_spec}`"
            if self.recorded_workflow_spec
            else ""
        )
        wal_note = " (with unmerged `-wal` frames replayed in sandbox)" if self.wal_replayed else ""
        lines = [
            f"### Reference Session `{self.name}` (`{self.source_directory}`{wf_note})",
            (
                f"- Staged files: `shared/` {self.shared_file_count} files "
                f"({self.shared_total_bytes:,} B), `knowledge_base/` {self.kb_article_count} "
                f"articles ({self.kb_total_bytes:,} B)"
            ),
        ]
        if not self.has_lineage_db:
            lines.append("- Exploration lineage: no `explorations/lineage.sqlite3` present.")
            return "\n".join(lines)
        lines.append(
            f"- Exploration lineage{wal_note}: {self.total_nodes} nodes "
            f"(`mature`={self.mature_count}, `retired`={self.retired_count}, "
            f"`exploring`={self.exploring_count}, `failed`={self.failed_count})"
        )
        if self.baseline_summary:
            lines.append(f"- Baseline `#0`: {self.baseline_summary}")
        if self.landmark_summaries:
            lines.append("- External reference landmarks:")
            lines.extend(f"  - {entry}" for entry in self.landmark_summaries)
        if self.frontier_summaries:
            lines.append("- Verified `mature` frontier nodes:")
            lines.extend(f"  - {entry}" for entry in self.frontier_summaries)
        if self.falsified_summaries:
            lines.append("- Recent retired or falsified branches:")
            lines.extend(f"  - {entry}" for entry in self.falsified_summaries)
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class WorkflowCheckBundle:
    """Layer-1 zero-token contract verification summary, coupled control IR, and rendered cross-sections."""

    workflow_name: str
    workflow_spec: str
    templates_checked: int
    branches_checked: int
    mcp_tools_checked: int
    violations: tuple[str, ...]
    advisories: tuple[str, ...]
    mcp_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]]
    cross_sections: Mapping[str, str]
    package_dir: Path | None = None
    companion_workflows: tuple[str, ...] = ()
    state_graphs: tuple[StateGraphSummary, ...] = ()
    context_documents: tuple[ContextDocument, ...] = ()
    reference_snapshots: tuple[ReferenceRealitySnapshot, ...] = ()
    coupled_inner_bundle: WorkflowCheckBundle | None = None
    role_lifecycles: tuple[RoleLifecycleSummary, ...] = ()
    wakeup_subscriptions: tuple[WakeupSubscriptionFact, ...] = ()
    wakeup_overlaps: tuple[str, ...] = ()
    artifact_dataflows: tuple[ArtifactDataflowEdge, ...] = ()

    def format_static_report(self) -> str:
        """Render a plain-text report of Layer-1 static contract verification."""
        return format_static_check_report(self)


@dataclass(frozen=True, slots=True)
class PillarVerdict:
    """Parsed binary `READY` or `BLOCKED` row from Layer-2's three-pillar gate matrix."""

    pillar: str
    verdict: PillarVerdictStatus
    reason: str = ""


def _clean_markdown_cell(raw_cell: str) -> str:
    """Strip Markdown bold, inline code ticks, and extra spacing from a table cell."""
    return raw_cell.strip().strip("*`_").strip()


def parse_pillar_verdicts(output: str) -> tuple[PillarVerdict, ...]:
    """Read the `| Pillar | Verdict | Blocking Reason / Evidence |` matrix from Layer 2.

    A row counts when its first cell names one of the three pillars (`Pillar 1`..`Pillar 3`,
    `第一支柱`..`第三支柱`) and a later cell is `READY` or `BLOCKED` once Markdown emphasis and
    inline code ticks are stripped. Duplicate rows for the same pillar number keep the more
    restrictive (`BLOCKED`) verdict so an accidental summary table cannot mask a failure.
    """
    by_key: dict[str, PillarVerdict] = {}
    ordered_keys: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [_clean_markdown_cell(cell) for cell in line.strip("|").split("|")]
        label_match = _PILLAR_ROW_LABEL_RE.search(cells[0]) if len(cells) >= 2 else None
        if label_match is None:
            continue
        raw_label = " ".join(label_match.group(0).split())
        norm_key = (
            raw_label.lower()
            .replace("第一支柱", "pillar 1")
            .replace("第二支柱", "pillar 2")
            .replace("第三支柱", "pillar 3")
        )
        norm_key = re.sub(r"第\s*([1-3])\s*支柱", r"pillar \1", norm_key)
        norm_key = re.sub(r"pillar\s*([1-3])", r"pillar \1", norm_key)
        for index, cell in enumerate(cells[1:], start=1):
            status_match = _PILLAR_VERDICT_CELL_RE.fullmatch(cell.upper())
            if status_match is None:
                continue
            status: PillarVerdictStatus = (
                "BLOCKED" if status_match.group(1) == "BLOCKED" else "READY"
            )
            reason = cells[index + 1] if index + 1 < len(cells) else ""
            candidate = PillarVerdict(
                pillar=raw_label,
                verdict=status,
                reason=reason,
            )
            existing = by_key.get(norm_key)
            if existing is None:
                ordered_keys.append(norm_key)
                by_key[norm_key] = candidate
            elif existing.verdict != "BLOCKED" and status == "BLOCKED":
                by_key[norm_key] = candidate
            break
    return tuple(by_key[key] for key in ordered_keys)


@dataclass(frozen=True, slots=True)
class WorkflowCognitiveCheckResult:
    """Read-only three-pillar `READY`/`BLOCKED` cognitive check output with aggregated cost metrics."""

    harness: str
    model: str | None
    output: str
    input_tokens: int
    output_tokens: int
    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    is_priced: bool = True
    elapsed_seconds: float = 0.0
    completed_rounds: int = 0
    shard_subsessions: int = 0
    budget_stopped: bool = False
    budget_usd: float | None = None
    report_path: Path | None = None

    @property
    def pillar_verdicts(self) -> tuple[PillarVerdict, ...]:
        """Return the parsed three-pillar `READY`/`BLOCKED` rows from `self.output`."""
        if self.budget_stopped:
            return ()
        return parse_pillar_verdicts(self.output)

    @property
    def blocked_pillars(self) -> tuple[PillarVerdict, ...]:
        """Return every pillar marked `BLOCKED`."""
        return tuple(item for item in self.pillar_verdicts if item.verdict == "BLOCKED")

    @property
    def fails_gate(self) -> bool:
        """Return `True` when pre-flight blocks unattended execution.

        Any `BLOCKED` pillar, a reached `--budget` stop, or an incomplete (< 3 pillars) verdict
        matrix blocks with exit code `1`. There is no intermediate pass-with-warnings tier.
        """
        if self.budget_stopped:
            return True
        verdicts = self.pillar_verdicts
        return len(verdicts) < 3 or any(item.verdict == "BLOCKED" for item in verdicts)

    def format_budget_pair(self) -> tuple[str, str]:
        """Return `(spent_label, cap_label)` without rounding `spent_label` down onto `cap_label`."""
        budget_val = self.budget_usd or 0.0
        cap_label = format_check_usd_cap(budget_val)
        spent_label = format_usd(self.cost_usd, partial=not self.is_priced)
        if self.cost_usd > budget_val and spent_label == cap_label:
            spent_label = f"${self.cost_usd:,.4f}"
        return spent_label, cap_label

    def format_verdict_line(self) -> str:
        """Format the one-line binary Layer-2 gate verdict shown above and below the report body."""
        if self.budget_stopped:
            spent_label, cap_label = self.format_budget_pair()
            round_word = "round" if self.completed_rounds == 1 else "rounds"
            return (
                f"Workflow pre-flight check BLOCKED by budget after {self.completed_rounds} "
                f"completed {round_word} (estimated spend {spent_label} exceeded {cap_label} budget; "
                "no verdict produced)"
            )
        verdicts = self.pillar_verdicts
        if len(verdicts) < 3:
            return (
                "Workflow pre-flight check BLOCKED (no complete 3-pillar READY/BLOCKED gate matrix; "
                "open the full report)"
            )
        blocked = self.blocked_pillars
        if blocked:
            labels = ", ".join(item.pillar for item in blocked)
            return f"Workflow pre-flight check BLOCKED (blocked pillars: {labels})"
        return "Workflow pre-flight check READY (all 3 pillars READY)"

    def format_usage_summary(self) -> str:
        """Format model, harness, shard sub-sessions, rounds, tokens, elapsed time, and USD cost."""
        model_label = self.model if self.model else "default"
        cost_label = format_usd(self.cost_usd, partial=not self.is_priced)
        shards_prefix = ""
        if self.shard_subsessions > 0:
            word = "shard worker" if self.shard_subsessions == 1 else "shard workers"
            shards_prefix = f"{self.shard_subsessions} {word} | "
        rounds_prefix = ""
        if self.completed_rounds > 0:
            round_word = "round" if self.completed_rounds == 1 else "rounds"
            rounds_prefix = f"{self.completed_rounds} {round_word} | "
        cache_suffix = ""
        if self.cache_read_tokens > 0:
            cache_suffix = f" ({format_token_count(self.cache_read_tokens)} cached)"
        time_suffix = ""
        if self.elapsed_seconds > 0:
            time_suffix = f" | {self.elapsed_seconds:.1f}s"
        return (
            f"{self.harness} ({model_label}) | "
            f"{shards_prefix}{rounds_prefix}"
            f"{format_token_count(self.input_tokens)} in{cache_suffix}, "
            f"{format_token_count(self.output_tokens)} out | "
            f"est. {cost_label}{time_suffix}"
        )


def format_check_seconds(seconds: float) -> str:
    """Format a positive check timeout in seconds without trailing zeros or scientific notation."""
    if float(seconds).is_integer():
        return str(int(seconds))
    return f"{seconds:.3f}".rstrip("0").rstrip(".") or f"{seconds:g}"


def format_check_usd_cap(amount: float) -> str:
    """Format a positive USD budget cap preserving sub-cent precision when specified."""
    if round(amount, 2) == amount:
        return f"${amount:,.2f}"
    return f"${amount:,.6f}".rstrip("0").rstrip(".")


def persist_workflow_check_report(
    bundle: WorkflowCheckBundle,
    cognitive: WorkflowCognitiveCheckResult,
    *,
    report_dir: Path | None = None,
) -> Path | None:
    """Persist the complete Layer-1 + Layer-2 `forersi check` report outside `--output-dir` and `--reference`.

    Stores reports under `user_state_dir() / "check-reports"` by default so read-only checks
    never mutate user session directories or reference trees.
    """
    target_dir = report_dir or (user_state_dir() / "check-reports")
    slug = _REPORT_SLUG_SANITIZE_RE.sub("-", bundle.workflow_name).strip("-") or "workflow"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    report_file = target_dir / f"{stamp}-{slug}.md"
    if report_file.exists():
        report_file = target_dir / f"{stamp}-{slug}-{datetime.now(UTC).microsecond:06d}.md"
    static_text = format_static_check_report(bundle)
    walkthrough_text = format_walkthrough_terminal_report(cognitive)
    full_body = f"# ForeRSI Check Report: {bundle.workflow_name}\n\n```text\n{static_text}\n```\n{walkthrough_text}\n"
    with suppress(OSError):
        write_private_text(report_file, full_body)
        return report_file
    return None


def format_static_check_report(bundle: WorkflowCheckBundle) -> str:
    """Format a plain-text Layer-1 contract verification summary for terminal stdout/stderr."""
    status_word = "FAILED" if bundle.violations else "PASSED"
    lines = [
        f"Workflow static contract check {status_word}: "
        f"{bundle.workflow_name} ({bundle.workflow_spec})"
    ]
    if bundle.package_dir is not None:
        companion_note = ""
        if bundle.companion_workflows:
            companion_note = f" | Companion sidecars: {', '.join(bundle.companion_workflows)}"
        lines.append(f"Package: {bundle.package_dir}{companion_note}")
    inner = bundle.coupled_inner_bundle
    if inner is not None:
        inner_companions = ""
        if inner.companion_workflows:
            inner_companions = f" | Inner sidecars: {', '.join(inner.companion_workflows)}"
        lines.append(
            f"Coupled inner workflow: {inner.workflow_name} ({inner.workflow_spec})"
            f"{inner_companions} | Inner templates: {inner.templates_checked} | "
            f"Inner MCP tools: {inner.mcp_tools_checked} | "
            f"Inner cross-sections: {len(inner.cross_sections)}"
        )
    lines.append(
        f"Templates verified: {bundle.templates_checked} "
        f"({bundle.branches_checked} conditional branches) | "
        f"MCP tools verified: {bundle.mcp_tools_checked} | "
        f"Cross-sections rendered: {len(bundle.cross_sections)}"
    )
    if bundle.role_lifecycles or bundle.wakeup_subscriptions or bundle.artifact_dataflows:
        overlap_note = (
            f" ({len(bundle.wakeup_overlaps)} cross-controller overlaps)"
            if bundle.wakeup_overlaps
            else ""
        )
        lines.append(
            f"Control & dataflow IR: {len(bundle.role_lifecycles)} role lifecycles | "
            f"{len(bundle.wakeup_subscriptions)} wakeup triggers{overlap_note} | "
            f"{len(bundle.artifact_dataflows)} Def-Use channels"
        )
    if bundle.reference_snapshots:
        ref_summaries = ", ".join(
            f"{snap.name} ({snap.total_nodes} nodes, {snap.shared_file_count} shared, {snap.kb_article_count} KB)"
            if snap.has_lineage_db
            else f"{snap.name} ({snap.shared_file_count} shared, {snap.kb_article_count} KB)"
            for snap in bundle.reference_snapshots
        )
        lines.append(f"Reference snapshots (zero-touch sandbox copy): {ref_summaries}")
    for heading, entries in (
        ("Violations", bundle.violations),
        ("Advisories", bundle.advisories),
    ):
        if not entries:
            continue
        lines.append(f"{heading} ({len(entries)}):")
        for index, entry in enumerate(entries, start=1):
            lines.append(f"  {index}. {entry}")
    return "\n".join(lines)


def format_walkthrough_terminal_report(result: WorkflowCognitiveCheckResult) -> str:
    """Format the Layer-2 verdict line, usage, saved report path, Markdown body, and closing verdict.

    The verdict line is printed both before and after the long body so whoever reads only the
    top or only the tail of the terminal output still sees whether the gate failed.
    """
    verdict_line = result.format_verdict_line()
    lines = [
        "",
        verdict_line,
        f"Read-only three-pillar pre-flight gate ({result.format_usage_summary()}):",
    ]
    if result.report_path is not None:
        lines.append(f"Full check report saved: {result.report_path}")
    lines.append(result.output)
    lines.append("")
    closing = f"forersi check result: {verdict_line}"
    if result.report_path is not None:
        closing += f" | Full report: {result.report_path}"
    lines.append(closing)
    return "\n".join(lines)
