# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Select workflow deployment mode from SQLite node 0 integrity and candidate hook scope.

Decision flow:
    plan_workflow_deployment --> _check_baseline_zero_integrity(lineage.sqlite3)
                             --> check changed_symbols against STRUCTURAL_RELOAD_TRIGGERS
                             --> emit live_overlay | stop_and_resume | clean_relaunch
"""

from __future__ import annotations

import sqlite3
from collections.abc import Set
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "OVERLAY_DELEGATED_HOOKS",
    "STRUCTURAL_RELOAD_TRIGGERS",
    "DeploymentDecision",
    "DeploymentMode",
    "plan_workflow_deployment",
]

DeploymentMode = Literal["live_overlay", "stop_and_resume", "clean_relaunch"]

OVERLAY_DELEGATED_HOOKS: frozenset[str] = frozenset(
    {
        "workflow_name",
        "prompts_dirs",
        "skills",
        "knowledge",
        "knowledge_dirs",
        "explorer_quota_cap",
        "extra_prompt_context",
        "effective_team_roles",
        "extra_role_tools",
        "compaction_reanchor_paths",
        "handoff_sections",
        "validate_direction_submission",
        "validate_exploration_submission",
        "validate_experiment_report",
        "validate_conclusion_submission",
    }
)
STRUCTURAL_RELOAD_TRIGGERS: frozenset[str] = frozenset(
    {
        "__init__",
        "agent_roles",
        "extra_subflow_workers",
        "run_workflow",
    }
)


@dataclass(frozen=True, slots=True)
class DeploymentDecision:
    """Selected inner-session deployment action and causal rationale."""

    mode: DeploymentMode
    baseline_clean: bool
    overlay_compatible: bool
    rationale: str


def plan_workflow_deployment(
    connection: sqlite3.Connection,
    *,
    expected_requests: int,
    changed_symbols: Set[str],
    in_flight_remaining_seconds: float = 0.0,
    in_flight_rerun_seconds: float = 0.0,
) -> DeploymentDecision:
    """Select the lightest sound deployment mode for a candidate workflow directory.

    Flow:
        _check_baseline_zero_integrity --> if invalid: return clean_relaunch
                                       --> intersect changed_symbols with STRUCTURAL_RELOAD_TRIGGERS
                                             +-- empty ------> return live_overlay
                                             +-> non-empty --> return stop_and_resume (+ drain hint)

    Called by an outer `rsi-default` seat before mutating `runtime/.workflow-switch` or
    stopping an inner session. Performs read-only SQLite queries without mutating `connection`.
    """
    baseline_ok, baseline_note = _check_baseline_zero_integrity(connection, expected_requests)
    structural_edits = sorted(changed_symbols & STRUCTURAL_RELOAD_TRIGGERS)
    overlay_ok = len(structural_edits) == 0

    if not baseline_ok:
        return DeploymentDecision(
            mode="clean_relaunch",
            baseline_clean=False,
            overlay_compatible=overlay_ok,
            rationale=f"Corrupted node 0 requires clean relaunch: {baseline_note}",
        )
    if overlay_ok:
        return DeploymentDecision(
            mode="live_overlay",
            baseline_clean=True,
            overlay_compatible=True,
            rationale="Verified node 0 and overlay-scoped edits qualify for .workflow-switch.",
        )
    should_drain = 0.0 < in_flight_remaining_seconds < 0.25 * in_flight_rerun_seconds
    drain_note = (
        "Drain active run before stopping." if should_drain else "Stop immediately and resume."
    )
    return DeploymentDecision(
        mode="stop_and_resume",
        baseline_clean=True,
        overlay_compatible=False,
        rationale=f"Structural edits {structural_edits} require host reload. {drain_note}",
    )


def _check_baseline_zero_integrity(
    connection: sqlite3.Connection,
    expected_requests: int,
) -> tuple[bool, str]:
    """Verify that node 0 settled maturely with 100% request coverage and verified artifacts."""
    row = connection.execute(
        "SELECT status, completed_requests, timed_out, artifact_verified "
        "FROM nodes WHERE node_id = 0"
    ).fetchone()
    if row is None:
        return (False, "Node 0 missing from lineage table.")
    status, completed_requests, timed_out, artifact_verified = row
    if status != "mature":
        return (False, f"Node 0 status is {status!r}, expected 'mature'.")
    if bool(timed_out) or int(completed_requests) < expected_requests:
        return (
            False,
            f"Node 0 truncated ({completed_requests}/{expected_requests} requests).",
        )
    if not bool(artifact_verified):
        return (False, "Node 0 raw artifacts failed verification.")
    return (True, "Node 0 verified complete.")
