# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Immutable data models and terminal report formatters for `forersi check`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from forersi.agent_runtimes.usage import format_token_count, format_usd

__all__ = [
    "ArtifactDataflowEdge",
    "ArtifactValidationStrength",
    "CadenceParameterFact",
    "ContextDocument",
    "ConversationContinuityKind",
    "DataflowChannelKind",
    "RoleLifecycleSummary",
    "StateGraphSummary",
    "StateStepSummary",
    "WakeupSignalFamily",
    "WakeupSubscriptionFact",
    "WorkflowCheckBundle",
    "WorkflowCognitiveCheckResult",
    "format_static_check_report",
    "format_walkthrough_terminal_report",
]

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
    coupled_inner_bundle: WorkflowCheckBundle | None = None
    role_lifecycles: tuple[RoleLifecycleSummary, ...] = ()
    wakeup_subscriptions: tuple[WakeupSubscriptionFact, ...] = ()
    wakeup_overlaps: tuple[str, ...] = ()
    artifact_dataflows: tuple[ArtifactDataflowEdge, ...] = ()

    def format_static_report(self) -> str:
        """Render a plain-text report of Layer-1 static contract verification."""
        return format_static_check_report(self)


@dataclass(frozen=True, slots=True)
class WorkflowCognitiveCheckResult:
    """Single-turn read-only cognitive walkthrough, STPA, and pre-mortem output with cost metrics."""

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

    def format_usage_summary(self) -> str:
        """Format model, harness, input/output tokens, elapsed wall time, and estimated USD cost."""
        model_label = self.model if self.model else "default"
        cost_label = format_usd(self.cost_usd, partial=not self.is_priced)
        cache_suffix = ""
        if self.cache_read_tokens > 0:
            cache_suffix = f" ({format_token_count(self.cache_read_tokens)} cached)"
        time_suffix = ""
        if self.elapsed_seconds > 0:
            time_suffix = f" | {self.elapsed_seconds:.1f}s"
        return (
            f"{self.harness} ({model_label}) | "
            f"{format_token_count(self.input_tokens)} in{cache_suffix}, "
            f"{format_token_count(self.output_tokens)} out | "
            f"est. {cost_label}{time_suffix}"
        )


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
    """Format the Layer-2 cognitive walkthrough heading, usage summary, and Markdown body."""
    return (
        f"\nCognitive walkthrough, STPA & four-trajectory pre-mortem "
        f"({result.format_usage_summary()}):\n"
        f"{result.output}"
    )
