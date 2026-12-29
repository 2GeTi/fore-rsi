# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner persistence for operator spend checkpoints (`runtime/operator_pause.json`).

Stores one-shot operator spend watermarks outside `runtime/workflow.json` so agents never observe
or reason about operator review checkpoints. Unlinks the file atomically once completely unarmed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object, write_private_text

__all__ = [
    "OperatorPauseState",
    "arm_operator_pause_from_delta",
    "operator_pause_record_path",
    "read_operator_pause_state",
    "resolve_initial_operator_pause_state",
    "write_operator_pause_state",
]

_OPERATOR_PAUSE_RECORD_NAME = "operator_pause.json"


@dataclass(frozen=True, slots=True)
class OperatorPauseState:
    """Operator-only runtime spend-checkpoint state stored in `runtime/operator_pause.json`."""

    pause_at_cost_usd: float | None = None
    armed_for_next_resume: bool = False
    triggered_spent_usd: float | None = None
    triggered_target_usd: float | None = None
    rev: int = 0

    @property
    def triggered_pause(self) -> tuple[float, float] | None:
        """Return `(spent_usd, target_usd)` when the session last paused at a spend checkpoint."""
        if self.triggered_spent_usd is not None and self.triggered_target_usd is not None:
            return (self.triggered_spent_usd, self.triggered_target_usd)
        return None


def operator_pause_record_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/operator_pause.json` (operator-only, invisible to all agents)."""
    return session_directory / WorkflowConfig.RUNTIME_DIR_NAME / _OPERATOR_PAUSE_RECORD_NAME


def read_operator_pause_state(session_directory: Path) -> OperatorPauseState:
    """Read operator-only spend-checkpoint state without mutating disk or `runtime/workflow.json`.

    Called by `WorkflowRunner`, `TaskPoolWorkflow`, `WorkProgressApp`, and SSH session mirrors.
    Returns a default unarmed `OperatorPauseState` when the file is absent or malformed.
    """
    raw = read_json_object(operator_pause_record_path(session_directory))
    if not isinstance(raw, Mapping):
        return OperatorPauseState()
    pause_at_cost = _parse_usd(raw.get("pause_at_cost_usd"), allow_zero=False)
    armed_for_next_resume = bool(raw.get("armed_for_next_resume")) and pause_at_cost is not None
    triggered_spent: float | None = None
    triggered_target: float | None = None
    raw_triggered = raw.get("triggered_pause")
    if isinstance(raw_triggered, Mapping):
        spent = _parse_usd(raw_triggered.get("spent_usd"), allow_zero=True)
        target = _parse_usd(raw_triggered.get("target_usd"), allow_zero=False)
        if spent is not None and target is not None:
            triggered_spent, triggered_target = spent, target
    raw_rev = raw.get("rev")
    rev = int(raw_rev) if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) else 0
    return OperatorPauseState(
        pause_at_cost_usd=pause_at_cost,
        armed_for_next_resume=armed_for_next_resume,
        triggered_spent_usd=triggered_spent,
        triggered_target_usd=triggered_target,
        rev=max(0, rev),
    )


def write_operator_pause_state(
    session_directory: Path,
    *,
    pause_at_cost_usd: float | None,
    armed_for_next_resume: bool = False,
    triggered_pause: tuple[float, float] | None = None,
    preserve_triggered: bool = False,
) -> OperatorPauseState:
    """Atomically persist `runtime/operator_pause.json`, unlinking it when completely unarmed.

    Called by `TaskPoolWorkflow`, `budget/modal.py`, and initial launch resolution. Increments
    `rev` monotonically on every persisted write and leaves zero residue when cleared.
    """
    path = operator_pause_record_path(session_directory)
    existing = read_operator_pause_state(session_directory)
    normalized_target = _parse_usd(pause_at_cost_usd, allow_zero=False)
    normalized_armed = bool(armed_for_next_resume) and normalized_target is not None
    effective_triggered = existing.triggered_pause if preserve_triggered else triggered_pause
    triggered_spent: float | None = None
    triggered_target: float | None = None
    if effective_triggered is not None:
        spent = _parse_usd(effective_triggered[0], allow_zero=True)
        target = _parse_usd(effective_triggered[1], allow_zero=False)
        if spent is not None and target is not None:
            triggered_spent, triggered_target = spent, target
    if normalized_target is None and triggered_spent is None:
        with suppress(OSError):
            path.unlink(missing_ok=True)
        return OperatorPauseState()
    next_rev = existing.rev + 1
    payload: dict[str, object] = {"rev": next_rev}
    if normalized_target is not None:
        payload["pause_at_cost_usd"] = normalized_target
        if normalized_armed:
            payload["armed_for_next_resume"] = True
    if triggered_spent is not None and triggered_target is not None:
        payload["triggered_pause"] = {
            "spent_usd": triggered_spent,
            "target_usd": triggered_target,
        }
    write_private_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return OperatorPauseState(
        pause_at_cost_usd=normalized_target,
        armed_for_next_resume=normalized_armed,
        triggered_spent_usd=triggered_spent,
        triggered_target_usd=triggered_target,
        rev=next_rev,
    )


def arm_operator_pause_from_delta(
    session_directory: Path,
    delta_usd: float,
    *,
    armed_for_next_resume: bool,
    preserve_triggered: bool = True,
) -> OperatorPauseState:
    """Arm `pause_at_cost_usd = effective_spent + delta_usd` in `runtime/operator_pause.json`.

    Called by `sessions.host` and `resolve_initial_operator_pause_state`. Raises `ValueError`
    when `delta_usd` is not a positive finite number.
    """
    normalized_delta = _parse_usd(delta_usd, allow_zero=False)
    if normalized_delta is None:
        raise ValueError("pause_after_cost must be a positive finite USD amount.")
    from forersi.workflow_runtimes.monitoring.budget_pacing import (
        resolve_effective_session_budget_and_usage,
    )

    baseline = resolve_effective_session_budget_and_usage(
        session_directory
    ).combined_usage.total.cost_usd
    target = round(max(0.0, baseline) + normalized_delta, 6)
    return write_operator_pause_state(
        session_directory,
        pause_at_cost_usd=target,
        armed_for_next_resume=armed_for_next_resume,
        preserve_triggered=preserve_triggered,
    )


def resolve_initial_operator_pause_state(
    session_directory: Path,
    workflow_config: WorkflowConfig,
    *,
    resume: bool,
    standby: bool,
    saved_state: OperatorPauseState,
    preserve_pause_at_cost: bool,
) -> OperatorPauseState:
    """Compute and persist initial `runtime/operator_pause.json` state on launch, standby, or resume."""
    delta = _parse_usd(workflow_config.pause_after_cost, allow_zero=False)
    if not resume:
        if delta is None:
            return OperatorPauseState()
        return write_operator_pause_state(
            session_directory,
            pause_at_cost_usd=round(delta, 6),
            armed_for_next_resume=False,
            triggered_pause=None,
        )
    if standby:
        if delta is not None:
            return arm_operator_pause_from_delta(
                session_directory,
                delta,
                armed_for_next_resume=True,
                preserve_triggered=True,
            )
        return saved_state
    if delta is not None:
        return arm_operator_pause_from_delta(
            session_directory,
            delta,
            armed_for_next_resume=False,
            preserve_triggered=False,
        )
    next_target = (
        saved_state.pause_at_cost_usd
        if (preserve_pause_at_cost or saved_state.armed_for_next_resume)
        else None
    )
    return write_operator_pause_state(
        session_directory,
        pause_at_cost_usd=next_target,
        armed_for_next_resume=False,
        triggered_pause=None,
    )


def _parse_usd(raw: object, *, allow_zero: bool) -> float | None:
    """Validate and round an optional finite USD amount (positive, or non-negative if `allow_zero`)."""
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    numeric = float(raw)
    if not math.isfinite(numeric) or (numeric < 0.0 if allow_zero else numeric <= 0.0):
        return None
    return round(numeric, 6)
