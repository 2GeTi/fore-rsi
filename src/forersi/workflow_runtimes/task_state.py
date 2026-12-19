# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lightweight read-only task budget and stop-latch readers shared by viewers and launchers."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from forersi.config import WorkflowConfig

TASK_DIR_NAME = "task"
TASK_STOP_FILENAME = "stop.json"
TASK_ELAPSED_FILENAME = "elapsed.json"

__all__ = [
    "TASK_DIR_NAME",
    "TASK_ELAPSED_FILENAME",
    "TASK_STOP_FILENAME",
    "CostBudgetRemaining",
    "HarnessBudgetSpec",
    "TaskBudgets",
    "TaskStop",
    "compute_cost_budget_remaining",
    "merge_harness_budget_spec",
    "normalize_budget_harness_key",
    "parse_reference_landmarks",
    "parse_task_budgets",
    "read_latest_task_revision",
    "read_reference_landmarks",
    "read_task_budgets",
    "read_task_stop",
]


def normalize_budget_harness_key(raw_name: str) -> str:
    """Normalize harness aliases (`agy` -> `antigravity`, `claude_code` -> `claude`)."""
    cleaned = raw_name.strip().lower()
    if cleaned == "agy":
        return "antigravity"
    if cleaned in ("claude_code", "claude-code"):
        return "claude"
    return cleaned


@dataclass(frozen=True, slots=True)
class CostBudgetRemaining:
    """Computed USD cost-budget status with honest unpriced/partial upper-bound semantics."""

    budget_usd: float
    used_usd: float | None = None
    remaining_usd: float | None = None
    partial: bool = False


def compute_cost_budget_remaining(
    budget_usd: float,
    *,
    used_tokens: int,
    used_cost_usd: float,
    has_cost: bool,
    partial_cost: bool,
) -> CostBudgetRemaining:
    """Compute honest remaining USD budget (`None` when spent tokens have no priced cost yet)."""
    if has_cost:
        return CostBudgetRemaining(
            budget_usd=budget_usd,
            used_usd=used_cost_usd,
            remaining_usd=max(0.0, budget_usd - used_cost_usd),
            partial=partial_cost,
        )
    if used_tokens == 0:
        return CostBudgetRemaining(
            budget_usd=budget_usd,
            used_usd=0.0,
            remaining_usd=budget_usd,
            partial=False,
        )
    return CostBudgetRemaining(budget_usd=budget_usd)


@dataclass(frozen=True)
class HarnessBudgetSpec:
    """Optional per-harness token and USD budget caps."""

    token_budget: int | None = None
    cost_budget: float | None = None


def merge_harness_budget_spec(
    existing: HarnessBudgetSpec | None,
    incoming: HarnessBudgetSpec,
) -> HarnessBudgetSpec:
    """Combine colliding harness-alias caps conservatively by keeping the tighter non-null bound."""
    if existing is None:
        return incoming
    token_budget = (
        min(existing.token_budget, incoming.token_budget)
        if existing.token_budget is not None and incoming.token_budget is not None
        else (existing.token_budget if existing.token_budget is not None else incoming.token_budget)
    )
    cost_budget = (
        min(existing.cost_budget, incoming.cost_budget)
        if existing.cost_budget is not None and incoming.cost_budget is not None
        else (existing.cost_budget if existing.cost_budget is not None else incoming.cost_budget)
    )
    return HarnessBudgetSpec(token_budget=token_budget, cost_budget=cost_budget)


@dataclass(frozen=True)
class TaskBudgets:
    """Declared whole-task and per-harness time, token, and USD cost caps for viewers/reports."""

    time_budget: float | None = None
    token_budget: int | None = None
    cost_budget: float | None = None
    harness_budgets: dict[str, HarnessBudgetSpec] = field(default_factory=dict)

    @property
    def has_any(self) -> bool:
        """Return whether at least one whole-task or per-harness budget cap is configured."""
        return (
            self.time_budget is not None
            or self.token_budget is not None
            or self.cost_budget is not None
            or bool(self.harness_budgets)
        )


@dataclass(frozen=True)
class TaskStop:
    """Latched task-wide stop decision (`deadline`, `budget`, `condition`, or `operator`) persisted to `stop.json`."""

    cause: Literal["deadline", "budget", "condition", "operator"]
    reason: str
    revision_number: int
    evidence: str | None = None

    @property
    def is_budget_limit(self) -> bool:
        """Return whether this stop represents a resumable time, token, or cost budget cap."""
        return self.cause in ("deadline", "budget")


def parse_task_budgets(payload: Mapping[str, object]) -> TaskBudgets:
    """Extract `TaskBudgets` from a raw `revision_<N>.json` dictionary without full validation."""
    raw_constraints = payload.get("constraints")
    constraints = raw_constraints if isinstance(raw_constraints, Mapping) else {}
    raw_time = constraints.get("time_budget")
    raw_tokens = constraints.get("token_budget")
    raw_cost = constraints.get("cost_budget")
    raw_harnesses = constraints.get("harness_budgets")
    harness_budgets: dict[str, HarnessBudgetSpec] = {}
    if isinstance(raw_harnesses, Mapping):
        for raw_key, raw_val in raw_harnesses.items():
            if (
                not isinstance(raw_key, str)
                or not raw_key.strip()
                or not isinstance(raw_val, Mapping)
            ):
                continue
            h_key = normalize_budget_harness_key(raw_key)
            h_tok = raw_val.get("token_budget")
            h_cost = raw_val.get("cost_budget")
            tok_val = (
                int(h_tok)
                if isinstance(h_tok, int) and not isinstance(h_tok, bool) and h_tok > 0
                else None
            )
            cost_val = (
                float(h_cost)
                if isinstance(h_cost, (int, float)) and not isinstance(h_cost, bool) and h_cost > 0
                else None
            )
            if tok_val is not None or cost_val is not None:
                harness_budgets[h_key] = merge_harness_budget_spec(
                    harness_budgets.get(h_key),
                    HarnessBudgetSpec(
                        token_budget=tok_val,
                        cost_budget=cost_val,
                    ),
                )
    return TaskBudgets(
        time_budget=(
            float(raw_time)
            if isinstance(raw_time, (int, float))
            and not isinstance(raw_time, bool)
            and raw_time > 0
            else None
        ),
        token_budget=(
            int(raw_tokens)
            if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) and raw_tokens > 0
            else None
        ),
        cost_budget=(
            float(raw_cost)
            if isinstance(raw_cost, (int, float))
            and not isinstance(raw_cost, bool)
            and raw_cost > 0
            else None
        ),
        harness_budgets=harness_budgets,
    )


def parse_reference_landmarks(
    payload: Mapping[str, object],
) -> tuple[tuple[str, str, str, float], ...]:
    """Extract `(condition, metric, label, value)` external reference landmarks from `revision_<N>.json`."""
    raw_list = payload.get("reference_benchmarks")
    if not isinstance(raw_list, list):
        return ()
    out: list[tuple[str, str, str, float]] = []
    for entry in raw_list:
        if not isinstance(entry, Mapping):
            continue
        cond = entry.get("condition")
        metric = entry.get("metric")
        label = entry.get("label")
        val = entry.get("value")
        if (
            isinstance(cond, str)
            and cond.strip()
            and isinstance(metric, str)
            and metric.strip()
            and isinstance(label, str)
            and label.strip()
            and isinstance(val, (int, float))
            and not isinstance(val, bool)
        ):
            out.append((cond.strip(), metric.strip(), label.strip(), float(val)))
    return tuple(out)


def read_latest_task_revision(session_directory: Path) -> Mapping[str, object] | None:
    """Load the latest `<session>/runtime/task/revision_<N>.json` object, or `None` if absent."""
    task_dir = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
    revision_number = 1
    latest: Path | None = None
    while (candidate := task_dir / f"revision_{revision_number}.json").is_file():
        latest = candidate
        revision_number += 1
    if latest is None:
        return None
    try:
        payload = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, Mapping) else None


def read_reference_landmarks(
    session_directory: Path,
) -> tuple[tuple[str, str, str, float], ...]:
    """Read `(condition, metric, label, value)` external landmarks from the latest task revision."""
    payload = read_latest_task_revision(session_directory)
    return parse_reference_landmarks(payload) if payload is not None else ()


def read_task_budgets(session_directory: Path) -> TaskBudgets:
    """Read `TaskBudgets` from the latest `<session>/runtime/task/revision_<N>.json`, if present."""
    payload = read_latest_task_revision(session_directory)
    return parse_task_budgets(payload) if payload is not None else TaskBudgets()


def read_task_stop(session_directory: Path) -> TaskStop | None:
    """Load `<session>/runtime/task/stop.json` for read-only viewers (`WorkProgressApp`), or `None` if absent."""
    stop_file = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME / TASK_STOP_FILENAME
    )
    try:
        contents = stop_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        raw = json.loads(contents)
        if not isinstance(raw, Mapping):
            raise TypeError("expected a JSON object")
        return TaskStop(**raw)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"Invalid task stop record at {stop_file}: {error}") from error
