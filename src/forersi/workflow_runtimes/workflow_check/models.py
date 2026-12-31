# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Data models, verdict parsing, and report formatting for `forersi check`."""

from __future__ import annotations

import re
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from forersi.config import user_state_dir
from forersi.utils.paths import write_private_text

__all__ = [
    "PillarGateStatus",
    "PillarVerdict",
    "StateGraphSummary",
    "WorkflowCheckBundle",
    "WorkflowCognitiveCheckResult",
    "format_walkthrough_terminal_report",
    "parse_pillar_verdicts",
    "persist_workflow_check_report",
]

PillarGateStatus = Literal["READY", "RISK", "BLOCKED"]

_TABLE_PILLAR_LABEL_RE = re.compile(
    r"(?:Pillar\s*([123])|第\s*([一二三123])\s*支柱)",
    re.IGNORECASE,
)
_TABLE_STATUS_CELL_RE = re.compile(r"^(READY|RISK|BLOCKED)$", re.IGNORECASE)
_BULLET_PILLAR_LINE_RE = re.compile(
    r"^\s*(?:[-*+]|\d+\.)?\s*\*{0,2}"
    r"Pillar\s+([123])(?:\s*\(([^)\n]{1,80})\))?"
    r"\*{0,2}\s*:\s*\*{0,2}(READY|RISK|BLOCKED)\*{0,2}"
    r"(?:\s*(?:—|--|-|:)\s*(.+))?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_ZH_NUMERALS: dict[str, int] = {"一": 1, "二": 2, "三": 3, "1": 1, "2": 2, "3": 3}
_STATUS_SEVERITY: dict[PillarGateStatus, int] = {"READY": 0, "RISK": 1, "BLOCKED": 2}
_REPORT_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True, slots=True)
class StateGraphSummary:
    """Static summary of a `StateGraph` (`steps`: state, template, exit_tools, allowed_next)."""

    graph_name: str
    role_name: str
    reset_origins: tuple[str, ...]
    steps: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...]


@dataclass(frozen=True, slots=True)
class PillarVerdict:
    """Structured `READY / RISK / BLOCKED` outcome for one walkthrough pillar."""

    number: int
    label: str
    status: PillarGateStatus
    summary: str


@dataclass(frozen=True, slots=True)
class WorkflowCheckBundle:
    """Layer-1 zero-token static verification result and real on-disk source paths."""

    workflow_spec: str
    workflow_name: str
    package_dir: Path | None
    source_dirs: tuple[Path, ...] = ()
    templates_checked: int = 0
    mcp_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]] = field(default_factory=dict)
    state_graphs: tuple[StateGraphSummary, ...] = ()
    violations: tuple[str, ...] = ()
    task_path: Path | None = None

    @property
    def mcp_tools_checked(self) -> int:
        return sum(len(tools) for tools in self.mcp_schemas.values())

    def format_static_report(self) -> str:
        """Format the Layer-1 zero-token static check summary for CLI output."""
        status = "FAILED" if self.violations else "PASSED"
        lines = [
            f"Workflow static check {status}: {self.workflow_name} ({self.workflow_spec})",
            f"Package: {self.package_dir or '(dynamic)'} | Templates: {self.templates_checked}"
            f" | Graphs: {len(self.state_graphs)} | MCP tools: {self.mcp_tools_checked}",
        ]
        lines.extend(f"  {index}. {item}" for index, item in enumerate(self.violations, start=1))
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class WorkflowCognitiveCheckResult:
    """Result of the Layer-2 zero-history read-only source walkthrough."""

    harness: str
    model: str | None
    output: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    is_priced: bool = True
    elapsed_seconds: float = 0.0
    pillar_verdicts: tuple[PillarVerdict, ...] = ()
    budget_stopped: bool = False
    report_path: Path | None = None

    @property
    def overall_status(self) -> PillarGateStatus:
        """Compute aggregate `READY / RISK / BLOCKED` gate status."""
        pillar_numbers = {verdict.number for verdict in self.pillar_verdicts}
        if (
            self.budget_stopped
            or pillar_numbers != {1, 2, 3}
            or any(verdict.status == "BLOCKED" for verdict in self.pillar_verdicts)
        ):
            return "BLOCKED"
        if any(verdict.status == "RISK" for verdict in self.pillar_verdicts):
            return "RISK"
        return "READY"

    def exit_code(self, *, allow_risk: bool = False) -> int:
        """Map `READY -> 0`, `RISK -> 3` (`0` with `--allow-risk`), `BLOCKED -> 1`."""
        status = self.overall_status
        if status == "READY":
            return 0
        if status == "RISK":
            return 0 if allow_risk else 3
        return 1


def _normalize_gate_status(raw_status: str) -> PillarGateStatus:
    upper = raw_status.upper()
    if upper == "READY":
        return "READY"
    if upper == "RISK":
        return "RISK"
    return "BLOCKED"


def parse_pillar_verdicts(markdown_text: str) -> tuple[PillarVerdict, ...]:
    """Extract `Pillar 1..3: READY | RISK | BLOCKED`, preferring Markdown gate table rows.

    Parses strict Markdown table rows first so inline discussion sentences in later prose
    cannot overwrite the gate table; falls back to line-start anchored bullet lines only for
    pillars absent from the table.
    """
    if not markdown_text:
        return ()

    table_verdicts: dict[int, PillarVerdict] = {}
    for raw_line in markdown_text.splitlines():
        stripped = raw_line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip().strip("*`_").strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 2:
            continue
        label_match = _TABLE_PILLAR_LABEL_RE.search(cells[0])
        if label_match is None:
            continue
        pillar_number = (
            int(label_match.group(1))
            if label_match.group(1)
            else _ZH_NUMERALS[label_match.group(2)]
        )
        paren_match = re.search(r"\(([^)]{1,80})\)", cells[0])
        label = paren_match.group(1).strip() if paren_match else f"Pillar {pillar_number}"
        for column_index, cell in enumerate(cells[1:], start=1):
            status_match = _TABLE_STATUS_CELL_RE.match(cell)
            if status_match is None:
                continue
            status = _normalize_gate_status(status_match.group(1))
            summary = cells[column_index + 1] if column_index + 1 < len(cells) else ""
            existing = table_verdicts.get(pillar_number)
            if existing is None or _STATUS_SEVERITY[status] > _STATUS_SEVERITY[existing.status]:
                table_verdicts[pillar_number] = PillarVerdict(
                    number=pillar_number,
                    label=label,
                    status=status,
                    summary=summary,
                )
            break

    by_number = dict(table_verdicts)
    for match in _BULLET_PILLAR_LINE_RE.finditer(markdown_text):
        pillar_number = int(match.group(1))
        if pillar_number in table_verdicts:
            continue
        label = (match.group(2) or "").strip() or f"Pillar {pillar_number}"
        status = _normalize_gate_status(match.group(3))
        summary = (match.group(4) or "").strip().strip("*`_ ")
        existing = by_number.get(pillar_number)
        if existing is None or _STATUS_SEVERITY[status] > _STATUS_SEVERITY[existing.status]:
            by_number[pillar_number] = PillarVerdict(
                number=pillar_number,
                label=label,
                status=status,
                summary=summary,
            )

    return tuple(by_number[number] for number in sorted(by_number))


def format_walkthrough_terminal_report(result: WorkflowCognitiveCheckResult) -> str:
    """Format the Layer-2 walkthrough report with top-and-bottom verdict lines."""
    verdict_line = f"Workflow check {result.overall_status}"
    if result.budget_stopped:
        verdict_line += " (budget cap)"
    cost_prefix = "$" if result.is_priced else "~$"
    cost_suffix = (
        f" {cost_prefix}{result.cost_usd:.4f}".rstrip("0").rstrip(".")
        if result.cost_usd > 0
        else ""
    )
    usage = (
        f"{result.harness} ({result.model or 'default'}) {result.elapsed_seconds:.1f}s "
        f"in={result.input_tokens:,} out={result.output_tokens:,}{cost_suffix}"
    )
    report_note = f"\nFull report: {result.report_path}" if result.report_path else ""
    return f"\n{verdict_line} [{usage}]{report_note}\n\n{result.output}\n\nforersi check: {verdict_line}"


def persist_workflow_check_report(
    *,
    bundle: WorkflowCheckBundle,
    result: WorkflowCognitiveCheckResult,
    report_dir: Path | None = None,
) -> Path | None:
    """Persist the check report under `user_state_dir() / 'check-reports'`."""
    target_dir = report_dir or (user_state_dir() / "check-reports")
    slug = _REPORT_SLUG_RE.sub("-", bundle.workflow_name).strip("-") or "workflow"
    now = datetime.now(UTC)
    timestamp = now.strftime("%Y%m%d-%H%M%S")
    report_path = target_dir / f"{timestamp}-{slug}.md"
    if report_path.exists():
        report_path = target_dir / f"{timestamp}-{slug}-{now.microsecond:06d}.md"
    body = (
        f"# ForeRSI Check: {bundle.workflow_name}\n\n"
        f"```text\n{bundle.format_static_report()}\n```\n"
        f"{format_walkthrough_terminal_report(result)}\n"
    )
    with suppress(OSError):
        write_private_text(report_path, body)
        return report_path
    return None
