# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Step schema and deterministic validator for `SidecarCheckerWorkflow`'s `VerifierAgent`."""

from __future__ import annotations

from typing import ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.types import RequiredText

__all__ = [
    "VerificationProbeDecision",
    "validate_verification_probe",
]


class VerificationProbeDecision(BaseModel):
    """Submit the isolated verification probe result for a candidate `#1+` promotion or finish claim."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_verification_probe"

    passed: bool = Field(
        description=(
            "True only when isolated adversarial, holdout, parity, and full-diff checks confirm "
            "the candidate's implementation, raw measurements, and task invariants without truncation, "
            "data leakage, silent fallback regressions, or broken build/test behavior. False to bounce "
            "the candidate immediately for author repair."
        )
    )
    invalidate_measurements: bool = Field(
        default=False,
        description=(
            "Set True only when `passed=False` and recorded measurements on this node are distorted "
            "(truncated workload, wrong dataset/condition, broken output parity, or benchmark leakage) "
            "and must be invalidated in ExplorationPool."
        ),
    )
    probe_summary: RequiredText = Field(
        description=(
            "Concise factual report of diffs inspected, adversarial/parity probe commands executed in "
            "`verification_workspace`, quantitative findings, and concrete repair instructions when "
            "`passed=False` (or verified boundary notes for blind Checker review when `passed=True`)."
        )
    )


def validate_verification_probe(
    decision: VerificationProbeDecision,
) -> VerificationProbeDecision:
    """Reject contradictory `passed=True` + `invalidate_measurements=True` probe verdicts."""
    if decision.passed and decision.invalidate_measurements:
        raise ToolError("Cannot set `invalidate_measurements=True` when `passed=True`.")
    return decision
