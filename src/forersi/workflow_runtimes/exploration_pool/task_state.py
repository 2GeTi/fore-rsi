# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Task budget, stop-latch, and session reference-landmark stores shared by runtimes and viewers.

Owns lightweight JSON readers for `<session>/runtime/task/revision_<N>.json` and `stop.json`, plus
the single-source reference landmark store `<session>/shared/reference_landmarks.json` that merges
Coordinator-declared `reference_benchmarks` with primary-study calibrated external anchors.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import stat
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from forersi.config import WorkflowConfig
from forersi.utils.paths import (
    is_foreign_os_path,
    read_json_object,
    replace_path,
    safe_expanduser,
    write_private_text,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task import ReferenceBenchmark

TASK_DIR_NAME = "task"
TASK_STOP_FILENAME = "stop.json"
TASK_ELAPSED_FILENAME = "elapsed.json"
TASK_CADENCE_REVISIONS_FILENAME = "cadence_revisions.json"
KNOWLEDGE_CURATION_REQUESTS_FILENAME = "knowledge_curation_requests.json"
SHARED_SUBDIR_NAME = "shared"
REFERENCE_LANDMARKS_FILENAME = "reference_landmarks.json"
DEFAULT_MAX_INFLIGHT_SYNTHESES = 2
DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES = 3
DEFAULT_IMPASSE_RESTUDY_STREAK = 3
DEFAULT_KNOWLEDGE_CURATION_INTERVAL = 6
DEFAULT_WATCHDOG_REFLECTION_INTERVAL = 5
CADENCE_CONSTRAINT_FIELDS: tuple[str, ...] = (
    "max_inflight_syntheses",
    "min_non_merge_nodes_between_syntheses",
    "impasse_restudy_streak",
    "knowledge_curation_interval",
    "watchdog_reflection_interval",
)
CADENCE_DEFAULT_VALUES: Mapping[str, int] = {
    "max_inflight_syntheses": DEFAULT_MAX_INFLIGHT_SYNTHESES,
    "min_non_merge_nodes_between_syntheses": DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
    "impasse_restudy_streak": DEFAULT_IMPASSE_RESTUDY_STREAK,
    "knowledge_curation_interval": DEFAULT_KNOWLEDGE_CURATION_INTERVAL,
    "watchdog_reflection_interval": DEFAULT_WATCHDOG_REFLECTION_INTERVAL,
}

type MetricDirection = Literal["higher", "lower"]
type ReferenceLandmarkKind = Literal[
    "oss_floor",
    "official_reference",
    "leaderboard_target",
    "theoretical_bound",
]

VALID_REFERENCE_LANDMARK_KINDS: frozenset[str] = frozenset(
    {
        "oss_floor",
        "official_reference",
        "leaderboard_target",
        "theoretical_bound",
    }
)
LEGACY_RANK_OR_MEDAL_RE = re.compile(
    r"(?:\b\d+(?:st|nd|rd|th)\b|第\s*\d+\s*[名位]|前\s*\d+\s*[名线])",
    re.IGNORECASE,
)

__all__ = [
    "CADENCE_CONSTRAINT_FIELDS",
    "CADENCE_DEFAULT_VALUES",
    "DEFAULT_IMPASSE_RESTUDY_STREAK",
    "DEFAULT_KNOWLEDGE_CURATION_INTERVAL",
    "DEFAULT_MAX_INFLIGHT_SYNTHESES",
    "DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES",
    "DEFAULT_WATCHDOG_REFLECTION_INTERVAL",
    "KNOWLEDGE_CURATION_REQUESTS_FILENAME",
    "REFERENCE_LANDMARKS_FILENAME",
    "TASK_CADENCE_REVISIONS_FILENAME",
    "TASK_DIR_NAME",
    "TASK_ELAPSED_FILENAME",
    "TASK_STOP_FILENAME",
    "CostBudgetRemaining",
    "ExplorationCadencePolicy",
    "HarnessBudgetSpec",
    "KnowledgeCurationRequest",
    "MetricDirection",
    "ReferenceLandmark",
    "ReferenceLandmarkKind",
    "TaskBudgets",
    "TaskStop",
    "compute_cost_budget_remaining",
    "enqueue_knowledge_curation_request",
    "is_cadence_override_superseded",
    "is_readonly_filesystem_path",
    "knowledge_curation_requests_path",
    "merge_harness_budget_spec",
    "normalize_budget_harness_key",
    "parse_authorized_public_ref_roots",
    "parse_reference_landmarks",
    "parse_task_budgets",
    "parse_task_exploration_policy",
    "pop_knowledge_curation_request",
    "read_authorized_public_ref_roots",
    "read_declared_knowledge_curation_interval",
    "read_latest_task_revision",
    "read_latest_task_revision_with_number",
    "read_no_external_benchmarks_confirmed",
    "read_reference_landmarks",
    "read_task_budgets",
    "read_task_cadence_revisions",
    "read_task_revision_by_number",
    "read_task_stop",
    "record_checker_falsified_landmarks",
    "resolve_default_knowledge_curation_interval",
    "resolve_effective_time_budget",
    "resolve_effective_watchdog_interval_seconds",
    "resolve_exploration_cadence_policy",
    "write_discovered_landmarks",
]


@dataclass(frozen=True, slots=True)
class ReferenceLandmark:
    """Normalized external reference anchor on a `(condition, metric)` axis."""

    condition: str
    metric: str
    label: str
    value: float
    unit: str = ""
    direction: MetricDirection | None = None
    kind: ReferenceLandmarkKind = "leaderboard_target"
    source_ref: str = ""
    reproducible_in_env: bool | None = None
    falsified_by_checker: bool = False
    falsified_by_node_id: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize this landmark into a plain JSON-compatible dictionary."""
        payload: dict[str, object] = {
            "condition": self.condition,
            "metric": self.metric,
            "label": self.label,
            "value": self.value,
            "unit": self.unit,
            "direction": self.direction,
            "kind": self.kind,
            "source_ref": self.source_ref,
            "reproducible_in_env": self.reproducible_in_env,
        }
        if self.falsified_by_checker:
            payload["falsified_by_checker"] = True
            if self.falsified_by_node_id:
                payload["falsified_by_node_id"] = self.falsified_by_node_id
        return payload


@dataclass(frozen=True, slots=True)
class CostBudgetRemaining:
    """Computed USD cost-budget status with honest unpriced/partial upper-bound semantics."""

    budget_usd: float
    used_usd: float | None = None
    remaining_usd: float | None = None
    partial: bool = False


@dataclass(frozen=True)
class HarnessBudgetSpec:
    """Optional per-harness token and USD budget caps."""

    token_budget: int | None = None
    cost_budget: float | None = None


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


@dataclass(frozen=True, slots=True)
class ExplorationCadencePolicy:
    """Resolved search-tree synthesis concurrency, merge spacing, restudy, knowledge, and Watchdog reflection cadence."""

    max_inflight_syntheses: int = DEFAULT_MAX_INFLIGHT_SYNTHESES
    min_non_merge_nodes_between_syntheses: int = DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES
    impasse_restudy_streak: int = DEFAULT_IMPASSE_RESTUDY_STREAK
    knowledge_curation_interval: int = DEFAULT_KNOWLEDGE_CURATION_INTERVAL
    watchdog_reflection_interval: int = DEFAULT_WATCHDOG_REFLECTION_INTERVAL
    has_overrides: bool = False

    def format_summary(self, *, is_zh: bool = False) -> str:
        """Format active exploration cadence, restudy, knowledge, and Watchdog reflection thresholds."""
        if is_zh:
            merge_cap = (
                "暂停多父合流"
                if self.max_inflight_syntheses == 0
                else f"在途多父合流上限 {self.max_inflight_syntheses}"
            )
            kb_cap = (
                "场内知识整理暂停"
                if self.knowledge_curation_interval == 0
                else f"每 {self.knowledge_curation_interval} 个节点整理知识"
            )
            wd_cap = (
                "看门狗战略反思已关闭"
                if self.watchdog_reflection_interval == 0
                else f"看门狗每 {self.watchdog_reflection_interval} 次巡检做战略反思"
            )
            source = "（运行时已动态调整）" if self.has_overrides else ""
            return (
                f"{merge_cap}，合流最小非合并间隔 "
                f"{self.min_non_merge_nodes_between_syntheses}，"
                f"卡点重学阈值 {self.impasse_restudy_streak}，"
                f"{kb_cap}，{wd_cap}{source}"
            )
        merge_cap = (
            "multi-parent merges paused"
            if self.max_inflight_syntheses == 0
            else f"max {self.max_inflight_syntheses} in-flight merges"
        )
        kb_cap = (
            "live knowledge curation paused"
            if self.knowledge_curation_interval == 0
            else f"knowledge curation every {self.knowledge_curation_interval} nodes"
        )
        wd_cap = (
            "watchdog strategic reflection off"
            if self.watchdog_reflection_interval == 0
            else f"watchdog strategic reflection every {self.watchdog_reflection_interval} check-ins"
        )
        source = " (live override)" if self.has_overrides else ""
        return (
            f"{merge_cap}, min non-merge spacing "
            f"{self.min_non_merge_nodes_between_syntheses}, "
            f"impasse restudy streak {self.impasse_restudy_streak}, "
            f"{kb_cap}, {wd_cap}{source}"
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

    @property
    def is_natural_completion(self) -> bool:
        """Return whether this stop represents a verified goal or stop-condition completion."""
        return not self.is_budget_limit and self.cause != "operator"


# ------------------------------------------------------------------
# Reference landmark single-source persistence and merged readers
# ------------------------------------------------------------------


def write_discovered_landmarks(
    session_directory: Path,
    discovered: Sequence[ReferenceBenchmark | ReferenceLandmark | Mapping[str, object]] = (),
    superseded_labels: Sequence[str] = (),
    *,
    no_external_benchmarks: bool | None = None,
) -> Path:
    """Atomically update `<session>/shared/reference_landmarks.json` with calibrated primary-study anchors.

    Called by primary-study completion handlers (`complete_primary_study`) and `Coordinator::submit_task`.
    Merges incoming `discovered` entries by `(condition, metric, label)` over any earlier calibrated
    landmarks in the same session, preserves prior blind-Checker falsification flags so workers cannot
    unilaterally clear `falsified_by_checker`, unions `superseded_labels`, and returns the persisted
    `<session>/shared/reference_landmarks.json` path.
    """
    resolved_session = session_directory.expanduser().resolve()
    landmarks_path = resolved_session / SHARED_SUBDIR_NAME / REFERENCE_LANDMARKS_FILENAME
    existing_landmarks, existing_superseded, existing_no_benchmarks = (
        read_discovered_landmarks_state(landmarks_path)
    )

    incoming_landmarks: list[ReferenceLandmark] = []
    for raw_item in discovered:
        converted = coerce_reference_landmark(raw_item)
        if converted is not None:
            incoming_landmarks.append(converted)

    merged_superseded = set(existing_superseded)
    for raw_label in superseded_labels:
        if isinstance(raw_label, str) and (cleaned := raw_label.strip()):
            merged_superseded.add(cleaned)

    newly_declared_labels = {
        key_variant
        for lm in incoming_landmarks
        for key_variant in (lm.label, f"{lm.condition}/{lm.label}")
    }
    merged_superseded.difference_update(newly_declared_labels)

    merged_by_key: dict[tuple[str, str, str], ReferenceLandmark] = {}
    for prior in existing_landmarks:
        if not is_landmark_superseded(prior, merged_superseded):
            merged_by_key[(prior.condition, prior.metric, prior.label)] = prior
    for current in incoming_landmarks:
        key = (current.condition, current.metric, current.label)
        prior_match = merged_by_key.get(key)
        if (
            prior_match is not None
            and prior_match.falsified_by_checker
            and not current.falsified_by_checker
        ):
            current = ReferenceLandmark(
                condition=current.condition,
                metric=current.metric,
                label=current.label,
                value=current.value,
                unit=current.unit,
                direction=current.direction,
                kind=current.kind,
                source_ref=current.source_ref,
                reproducible_in_env=current.reproducible_in_env,
                falsified_by_checker=True,
                falsified_by_node_id=prior_match.falsified_by_node_id,
            )
        merged_by_key[key] = current

    effective_no_benchmarks = (
        bool(no_external_benchmarks)
        if no_external_benchmarks is not None
        else existing_no_benchmarks
    ) and not bool(merged_by_key)

    payload: dict[str, object] = {
        "landmarks": [lm.to_dict() for lm in merged_by_key.values()],
        "superseded_labels": sorted(merged_superseded),
        "no_external_benchmarks": effective_no_benchmarks,
    }
    write_private_text(
        landmarks_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    return landmarks_path


def record_checker_falsified_landmarks(
    session_directory: Path,
    landmark_labels: Sequence[str],
    *,
    falsified_by_node_id: str,
) -> int:
    """Persist blind-Checker-confirmed physical disproofs onto matching `ReferenceLandmark` entries."""
    targets = {
        cleaned.lower()
        for raw in landmark_labels
        if isinstance(raw, str) and (cleaned := raw.strip())
    }
    if not targets:
        return 0
    resolved_session = session_directory.expanduser().resolve()
    landmarks_path = resolved_session / SHARED_SUBDIR_NAME / REFERENCE_LANDMARKS_FILENAME
    _, existing_superseded, existing_no_benchmarks = read_discovered_landmarks_state(landmarks_path)
    active_landmarks = read_reference_landmarks(resolved_session)
    if not active_landmarks:
        return 0

    clean_node_id = falsified_by_node_id.strip().lstrip("#")
    updated: list[ReferenceLandmark] = []
    falsified_count = 0
    for lm in active_landmarks:
        matches = (
            lm.label.strip().lower() in targets
            or f"{lm.condition.strip().lower()}/{lm.label.strip().lower()}" in targets
        )
        if matches:
            falsified_count += 1
            updated.append(
                ReferenceLandmark(
                    condition=lm.condition,
                    metric=lm.metric,
                    label=lm.label,
                    value=lm.value,
                    unit=lm.unit,
                    direction=lm.direction,
                    kind=lm.kind,
                    source_ref=lm.source_ref,
                    reproducible_in_env=lm.reproducible_in_env,
                    falsified_by_checker=True,
                    falsified_by_node_id=clean_node_id or lm.falsified_by_node_id,
                )
            )
        else:
            updated.append(lm)

    if falsified_count > 0:
        payload: dict[str, object] = {
            "landmarks": [lm.to_dict() for lm in updated],
            "superseded_labels": sorted(existing_superseded),
            "no_external_benchmarks": existing_no_benchmarks and not bool(updated),
        }
        write_private_text(
            landmarks_path,
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        )
    return falsified_count


def read_no_external_benchmarks_confirmed(session_directory: Path) -> bool:
    """Return `True` when `STUDY_PRIMARY` explicitly confirmed an open problem with zero external benchmarks."""
    resolved_session = session_directory.expanduser().resolve()
    landmarks_path = resolved_session / SHARED_SUBDIR_NAME / REFERENCE_LANDMARKS_FILENAME
    _, _, no_benchmarks = read_discovered_landmarks_state(landmarks_path)
    return no_benchmarks and not bool(read_reference_landmarks(resolved_session))


def read_reference_landmarks(
    session_directory: Path,
) -> tuple[ReferenceLandmark, ...]:
    """Merge latest `TaskRevision` `reference_benchmarks` with `shared/reference_landmarks.json`.

    Entries in `shared/reference_landmarks.json` override matching `(condition, metric, label)`
    drafts from `runtime/task/revision_<N>.json`, and draft entries whose labels appear in
    `superseded_labels` are excluded. Returns `()` when no external anchors exist.
    """
    resolved_session = session_directory.expanduser().resolve()
    revision_payload = read_latest_task_revision(resolved_session)
    revision_landmarks = (
        parse_reference_landmarks(revision_payload) if revision_payload is not None else ()
    )
    shared_path = resolved_session / SHARED_SUBDIR_NAME / REFERENCE_LANDMARKS_FILENAME
    discovered_landmarks, superseded_labels = read_discovered_landmarks_file(shared_path)

    if not revision_landmarks and not discovered_landmarks:
        return ()

    merged: dict[tuple[str, str, str], ReferenceLandmark] = {}
    for rev_lm in revision_landmarks:
        if not is_landmark_superseded(rev_lm, superseded_labels):
            merged[(rev_lm.condition, rev_lm.metric, rev_lm.label)] = rev_lm
    for disc_lm in discovered_landmarks:
        merged[(disc_lm.condition, disc_lm.metric, disc_lm.label)] = disc_lm
    return tuple(merged.values())


def parse_reference_landmarks(
    payload: Mapping[str, object],
) -> tuple[ReferenceLandmark, ...]:
    """Extract normalized `ReferenceLandmark` entries from a raw `revision_<N>.json` mapping."""
    raw_list = payload.get("reference_benchmarks")
    if not isinstance(raw_list, list):
        return ()
    out: list[ReferenceLandmark] = []
    for entry in raw_list:
        if isinstance(entry, Mapping) and (parsed := parse_landmark_mapping(entry)) is not None:
            out.append(parsed)
    return tuple(out)


def read_discovered_landmarks_file(
    landmarks_path: Path,
) -> tuple[tuple[ReferenceLandmark, ...], frozenset[str]]:
    """Read `(landmarks, superseded_labels)` from `shared/reference_landmarks.json` if present."""
    landmarks, superseded, _ = read_discovered_landmarks_state(landmarks_path)
    return landmarks, superseded


def read_discovered_landmarks_state(
    landmarks_path: Path,
) -> tuple[tuple[ReferenceLandmark, ...], frozenset[str], bool]:
    """Read `(landmarks, superseded_labels, no_external_benchmarks)` from `shared/reference_landmarks.json`."""
    if not landmarks_path.is_file():
        return (), frozenset(), False
    try:
        raw = json.loads(landmarks_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return (), frozenset(), False

    raw_entries: object
    raw_superseded: object = ()
    no_external_benchmarks = False
    if isinstance(raw, list):
        raw_entries = raw
    elif isinstance(raw, Mapping):
        raw_entries = raw.get("landmarks", ())
        raw_superseded = raw.get("superseded_labels", ())
        no_external_benchmarks = raw.get("no_external_benchmarks") is True
    else:
        return (), frozenset(), False

    landmarks: list[ReferenceLandmark] = []
    if isinstance(raw_entries, list):
        for entry in raw_entries:
            if isinstance(entry, Mapping) and (parsed := parse_landmark_mapping(entry)) is not None:
                landmarks.append(parsed)

    superseded: set[str] = set()
    if isinstance(raw_superseded, list):
        for item in raw_superseded:
            if isinstance(item, str) and (cleaned := item.strip()):
                superseded.add(cleaned)
    return tuple(landmarks), frozenset(superseded), (no_external_benchmarks and not landmarks)


def coerce_reference_landmark(raw_item: object) -> ReferenceLandmark | None:
    """Convert a `ReferenceBenchmark` model, `ReferenceLandmark`, or mapping into `ReferenceLandmark`."""
    if isinstance(raw_item, ReferenceLandmark):
        return raw_item
    if isinstance(raw_item, Mapping):
        return parse_landmark_mapping(raw_item)
    dump_fn = getattr(raw_item, "model_dump", None)
    if callable(dump_fn):
        dumped = dump_fn()
        if isinstance(dumped, Mapping):
            return parse_landmark_mapping(dumped)
    return None


def parse_landmark_mapping(entry: Mapping[str, object]) -> ReferenceLandmark | None:
    """Validate and normalize one raw JSON dictionary into a `ReferenceLandmark`."""
    cond = entry.get("condition", "default")
    metric = entry.get("metric")
    label = entry.get("label")
    val = entry.get("value")
    if (
        not isinstance(cond, str)
        or not cond.strip()
        or not isinstance(metric, str)
        or not metric.strip()
        or not isinstance(label, str)
        or not label.strip()
        or not isinstance(val, (int, float))
        or isinstance(val, bool)
        or not math.isfinite(float(val))
    ):
        return None

    clean_label = label.strip()
    raw_unit = entry.get("unit")
    unit = raw_unit.strip() if isinstance(raw_unit, str) else ""

    raw_dir = entry.get("direction")
    direction: MetricDirection | None = (
        cast("MetricDirection", raw_dir) if raw_dir in ("higher", "lower") else None
    )

    raw_kind = entry.get("kind")
    if isinstance(raw_kind, str) and raw_kind in VALID_REFERENCE_LANDMARK_KINDS:
        kind = cast("ReferenceLandmarkKind", raw_kind)
    else:
        kind = infer_legacy_landmark_kind(clean_label)

    raw_source = entry.get("source_ref")
    source_ref = raw_source.strip() if isinstance(raw_source, str) else ""

    raw_repro = entry.get("reproducible_in_env")
    reproducible_in_env = raw_repro if isinstance(raw_repro, bool) else None
    falsified_by_checker = entry.get("falsified_by_checker") is True
    raw_falsified_node = entry.get("falsified_by_node_id")
    falsified_by_node_id = raw_falsified_node.strip() if isinstance(raw_falsified_node, str) else ""

    return ReferenceLandmark(
        condition=cond.strip(),
        metric=metric.strip(),
        label=clean_label,
        value=float(val),
        unit=unit,
        direction=direction,
        kind=kind,
        source_ref=source_ref,
        reproducible_in_env=reproducible_in_env,
        falsified_by_checker=falsified_by_checker,
        falsified_by_node_id=falsified_by_node_id,
    )


def infer_legacy_landmark_kind(label: str) -> ReferenceLandmarkKind:
    """Classify pre-schema `reference_benchmarks` entries that lacked an explicit `kind` field."""
    lower = label.lower()
    if any(
        token in lower
        for token in (
            "theoretical",
            "roofline",
            "upper bound",
            "lower bound",
            "shannon",
            "carnot",
            "理论",
            "上界",
            "下界",
            "极限",
        )
    ):
        return "theoretical_bound"
    if any(token in lower for token in ("official", "starter", "golden", "官方")):
        return "official_reference"
    if (
        any(
            token in lower
            for token in (
                "record",
                "leaderboard",
                "sota",
                "target",
                "human",
                "tas",
                "medal",
                "gold",
                "silver",
                "bronze",
                "place",
                "top ",
                "1st",
                "2nd",
                "3rd",
                "纪录",
                "金牌",
                "银牌",
                "铜牌",
                "奖牌",
                "榜",
                "目标",
            )
        )
        or LEGACY_RANK_OR_MEDAL_RE.search(lower) is not None
    ):
        return "leaderboard_target"
    return "oss_floor"


def is_landmark_superseded(
    landmark: ReferenceLandmark, superseded_labels: frozenset[str] | set[str]
) -> bool:
    """Return True when `landmark` matches a draft label explicitly superseded during primary study."""
    return (
        landmark.label in superseded_labels
        or f"{landmark.condition}/{landmark.label}" in superseded_labels
    )


# ------------------------------------------------------------------
# Task budget, revision, and stop-latch readers
# ------------------------------------------------------------------


def normalize_budget_harness_key(raw_name: str) -> str:
    """Normalize harness aliases (`agy` -> `antigravity`, `claude_code` -> `claude`)."""
    cleaned = raw_name.strip().lower()
    if cleaned == "agy":
        return "antigravity"
    if cleaned in ("claude_code", "claude-code"):
        return "claude"
    return cleaned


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


def _coerce_non_negative_int(raw: object, *, minimum: int, default: int) -> int:
    """Parse a strict JSON integer bounded below by `minimum`, falling back to `default`."""
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= minimum:
        return int(raw)
    return default


def read_declared_knowledge_curation_interval(payload: Mapping[str, object] | None) -> int | None:
    """Return an explicitly configured `constraints.knowledge_curation_interval`, or `None` when omitted."""
    if not isinstance(payload, Mapping):
        return None
    sub = payload.get("task_submission", payload)
    raw_constraints = sub.get("constraints") if isinstance(sub, Mapping) else None
    if not isinstance(raw_constraints, Mapping):
        return None
    raw_kb = raw_constraints.get("knowledge_curation_interval")
    if isinstance(raw_kb, int) and not isinstance(raw_kb, bool) and raw_kb >= 0:
        return int(raw_kb)
    return None


def count_active_or_configured_explorer_slots(
    session_directory: Path | None = None,
    *,
    payload: Mapping[str, object] | None = None,
) -> int:
    """Return active or configured `Explorer` slot concurrency (`0` if unconfigured)."""
    explorer_slots = 0
    if session_directory is not None:
        resolved = session_directory.expanduser().resolve()
        states_file = resolved / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        if states_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                raw_states = json.loads(states_file.read_text(encoding="utf-8"))
                members = raw_states.get("members") if isinstance(raw_states, Mapping) else None
                if isinstance(members, list):
                    explorer_slots = sum(
                        1
                        for entry in members
                        if isinstance(entry, Mapping)
                        and entry.get("role") == "Explorer"
                        and str(entry.get("state") or "").strip().lower()
                        not in ("retired", "failed")
                    )
        if explorer_slots <= 0 and payload is None:
            payload = read_latest_task_revision(resolved)

    if explorer_slots <= 0 and isinstance(payload, Mapping):
        sub = payload.get("task_submission", payload)
        team = sub.get("agent_team") if isinstance(sub, Mapping) else None
        roles = team.get("roles") if isinstance(team, Mapping) else None
        raw_explorers = roles.get("Explorer") if isinstance(roles, Mapping) else None
        if isinstance(raw_explorers, list):
            for alloc in raw_explorers:
                if isinstance(alloc, Mapping):
                    quota = alloc.get("quota")
                    if isinstance(quota, int) and not isinstance(quota, bool) and quota > 0:
                        explorer_slots += quota
    return explorer_slots


def _extract_raw_time_budget(payload: Mapping[str, object] | None) -> float | None:
    """Return positive finite `constraints.time_budget` in seconds from `payload`, or `None`."""
    if not isinstance(payload, Mapping):
        return None
    sub = payload.get("task_submission", payload)
    raw_constraints = sub.get("constraints") if isinstance(sub, Mapping) else None
    if not isinstance(raw_constraints, Mapping):
        return None
    raw_time = raw_constraints.get("time_budget")
    if (
        isinstance(raw_time, int | float)
        and not isinstance(raw_time, bool)
        and math.isfinite(float(raw_time))
        and float(raw_time) > 0.0
    ):
        return float(raw_time)
    return None


def resolve_effective_time_budget(
    session_directory: Path | None = None,
    *,
    payload: Mapping[str, object] | None = None,
) -> float | None:
    """Resolve positive finite `constraints.time_budget` in seconds, falling back to a coupled outer RSI session."""
    direct = _extract_raw_time_budget(payload)
    if direct is not None:
        return direct
    if session_directory is None:
        return None
    resolved = session_directory.expanduser().resolve()
    own_budget = _extract_raw_time_budget(read_latest_task_revision(resolved))
    if own_budget is not None:
        return own_budget
    from forersi.workflow_runtimes.monitoring.budget_pacing import read_parent_outer_session_dir

    if outer_dir := read_parent_outer_session_dir(resolved):
        return _extract_raw_time_budget(read_latest_task_revision(outer_dir))
    return None


def resolve_effective_watchdog_interval_seconds(
    payload: Mapping[str, object] | None,
    *,
    session_directory: Path | None = None,
    default: int = 1800,
) -> int | None:
    """Resolve Watchdog check-in interval calibrated to physical `time_budget` scale.

    Returns `None` only when `agent_team.watchdog_interval_seconds` is explicitly `null`.
    When a finite `constraints.time_budget` is present (including inherited from a coupled outer
    RSI session), scales the default interval smoothly via `compute_proportional_pacing`
    (`~time_budget * (0.45 - 0.15 * horizon_scale)`, saturating at `default` on multi-hour runs)
    and caps explicit overrides at half the total task budget.
    """
    configured: int | None = default
    if isinstance(payload, Mapping):
        sub = payload.get("task_submission", payload)
        team = sub.get("agent_team") if isinstance(sub, Mapping) else None
        if isinstance(team, Mapping) and "watchdog_interval_seconds" in team:
            raw_val = team.get("watchdog_interval_seconds")
            if raw_val is None:
                return None
            if (
                isinstance(raw_val, int | float)
                and not isinstance(raw_val, bool)
                and math.isfinite(float(raw_val))
                and float(raw_val) > 0.0
            ):
                configured = max(1, round(float(raw_val)))
    assert configured is not None
    time_budget = resolve_effective_time_budget(session_directory, payload=payload)
    if time_budget is None:
        return configured
    from forersi.workflow_runtimes.monitoring.budget_pacing import compute_proportional_pacing

    pacing = compute_proportional_pacing(
        time_budget_seconds=time_budget,
        configured_watchdog_default=default,
    )
    if configured == default:
        return pacing.watchdog_fallback_seconds
    half_budget_cap = max(60, round(time_budget * 0.5))
    return min(configured, half_budget_cap)


def resolve_default_knowledge_curation_interval(
    session_directory: Path | None = None,
    *,
    payload: Mapping[str, object] | None = None,
    explorer_slots: int | None = None,
) -> int:
    """Resolve horizon-scaled default curation interval (`2..max(6, explorer_slots)` via `ProportionalPacingSnapshot`)."""
    effective_payload = payload
    if effective_payload is None and session_directory is not None:
        effective_payload = read_latest_task_revision(session_directory.expanduser().resolve())
    resolved_slots = (
        max(1, int(explorer_slots))
        if explorer_slots is not None
        else max(
            1,
            count_active_or_configured_explorer_slots(
                session_directory,
                payload=effective_payload,
            ),
        )
    )
    time_budget = resolve_effective_time_budget(
        session_directory,
        payload=effective_payload,
    )
    if time_budget is None:
        return max(DEFAULT_KNOWLEDGE_CURATION_INTERVAL, resolved_slots)
    from forersi.workflow_runtimes.monitoring.budget_pacing import compute_proportional_pacing

    return compute_proportional_pacing(
        time_budget_seconds=time_budget,
        explorer_slots=resolved_slots,
    ).default_knowledge_curation_interval


def parse_task_exploration_policy(
    payload: Mapping[str, object] | None,
    *,
    session_directory: Path | None = None,
) -> ExplorationCadencePolicy:
    """Extract declared `ExplorationCadencePolicy` fields from a raw `revision_<N>.json` mapping."""
    if not isinstance(payload, Mapping):
        return ExplorationCadencePolicy(
            knowledge_curation_interval=resolve_default_knowledge_curation_interval(
                session_directory
            )
        )
    sub = payload.get("task_submission", payload)
    raw_constraints = sub.get("constraints") if isinstance(sub, Mapping) else None
    constraints = raw_constraints if isinstance(raw_constraints, Mapping) else {}
    explicit_kb = read_declared_knowledge_curation_interval(payload)
    resolved_kb = (
        explicit_kb
        if explicit_kb is not None
        else resolve_default_knowledge_curation_interval(session_directory, payload=payload)
    )
    return ExplorationCadencePolicy(
        max_inflight_syntheses=_coerce_non_negative_int(
            constraints.get("max_inflight_syntheses"),
            minimum=0,
            default=DEFAULT_MAX_INFLIGHT_SYNTHESES,
        ),
        min_non_merge_nodes_between_syntheses=_coerce_non_negative_int(
            constraints.get("min_non_merge_nodes_between_syntheses"),
            minimum=0,
            default=DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
        ),
        impasse_restudy_streak=_coerce_non_negative_int(
            constraints.get("impasse_restudy_streak"),
            minimum=1,
            default=DEFAULT_IMPASSE_RESTUDY_STREAK,
        ),
        knowledge_curation_interval=resolved_kb,
        watchdog_reflection_interval=_coerce_non_negative_int(
            constraints.get("watchdog_reflection_interval"),
            minimum=0,
            default=DEFAULT_WATCHDOG_REFLECTION_INTERVAL,
        ),
    )


def read_task_revision_by_number(
    session_directory: Path,
    revision_number: int,
) -> Mapping[str, object] | None:
    """Load `<session>/runtime/task/revision_<revision_number>.json` when present."""
    if revision_number < 1:
        return None
    candidate = (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / TASK_DIR_NAME
        / f"revision_{revision_number}.json"
    )
    if not candidate.is_file():
        return None
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, Mapping) else None


def read_latest_task_revision_with_number(
    session_directory: Path,
) -> tuple[int, Mapping[str, object] | None]:
    """Load `(revision_number, payload)` for the latest `<session>/runtime/task/revision_<N>.json`."""
    task_dir = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
    revision_number = 1
    latest: Path | None = None
    latest_num = 0
    while (candidate := task_dir / f"revision_{revision_number}.json").is_file():
        latest = candidate
        latest_num = revision_number
        revision_number += 1
    if latest is None:
        return 0, None
    try:
        payload = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return 0, None
    return (latest_num, payload) if isinstance(payload, Mapping) else (0, None)


def read_latest_task_revision(session_directory: Path) -> Mapping[str, object] | None:
    """Load the latest `<session>/runtime/task/revision_<N>.json` object, or `None` if absent."""
    _, payload = read_latest_task_revision_with_number(session_directory)
    return payload


def _is_windows_readonly_dir(path: Path) -> bool:
    """Probe non-destructive `FILE_ADD_FILE` directory write access on Windows via `CreateFileW`."""
    win_dll_cls = getattr(ctypes, "WinDLL", None)
    if win_dll_cls is None:
        return not os.access(path, os.W_OK)
    kernel32 = win_dll_cls("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    invalid_handle = ctypes.c_void_p(-1).value
    handle = kernel32.CreateFileW(
        str(path),
        0x0002,  # FILE_ADD_FILE
        0x00000007,  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
        None,
        3,  # OPEN_EXISTING
        0x02000000,  # FILE_FLAG_BACKUP_SEMANTICS
        None,
    )
    if handle == invalid_handle:
        get_last_error = getattr(ctypes, "get_last_error", None)
        return bool(
            callable(get_last_error) and get_last_error() in (5, 19)
        )  # ERROR_ACCESS_DENIED, ERROR_WRITE_PROTECT
    kernel32.CloseHandle(handle)
    return False


def _is_posix_readonly_mount(path: Path) -> bool:
    """Return `True` when `path` resides on a POSIX read-only mounted filesystem (`ST_RDONLY`)."""
    statvfs = getattr(os, "statvfs", None)
    st_rdonly = getattr(os, "ST_RDONLY", 0)
    if not callable(statvfs) or not st_rdonly:
        return False
    with suppress(OSError):
        return bool(statvfs(path).f_flag & st_rdonly)
    return False


def is_readonly_filesystem_path(path: Path) -> bool:
    """Return `True` when `path` exists on disk and is not writable by the current user/mount."""
    try:
        st = path.stat()
    except OSError:
        return False
    if os.name == "nt":
        if stat.S_ISDIR(st.st_mode):
            return _is_windows_readonly_dir(path)
        file_attrs = getattr(st, "st_file_attributes", 0)
        readonly_flag = getattr(stat, "FILE_ATTRIBUTE_READONLY", 0)
        return bool(
            (readonly_flag and (file_attrs & readonly_flag))
            or (st.st_mode & stat.S_IWRITE) == 0
            or not os.access(path, os.W_OK)
        )
    if _is_posix_readonly_mount(path):
        return True
    geteuid = getattr(os, "geteuid", None)
    if callable(geteuid) and geteuid() == 0:
        return (st.st_mode & 0o222) == 0 or not os.access(path, os.W_OK)
    return not os.access(path, os.W_OK)


def _read_session_launch_cwds(session_root: Path, launch_cwd: Path | None) -> tuple[Path, ...]:
    """Collect resolved launch/agent working directories from `runtime/workflow.json` and caller hints."""
    raw_dirs: list[Path] = []
    if launch_cwd is not None:
        raw_dirs.append(launch_cwd)
    wf_record = read_json_object(session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow.json")
    if wf_record is not None:
        for key in ("working_directory", "agent_working_directory"):
            raw_val = wf_record.get(key)
            if (
                isinstance(raw_val, str)
                and raw_val.strip()
                and (expanded := safe_expanduser(raw_val.strip())) is not None
            ):
                raw_dirs.append(expanded)
    resolved_dirs: list[Path] = []
    for cand in raw_dirs:
        with suppress(OSError, ValueError):
            res = cand.expanduser().resolve()
            if res != res.parent and res not in resolved_dirs:
                resolved_dirs.append(res)
    return tuple(resolved_dirs)


def parse_authorized_public_ref_roots(
    payload: Mapping[str, object] | None,
    *,
    session_directory: Path,
    launch_cwd: Path | None = None,
) -> tuple[Path, ...]:
    """Validate Coordinator-declared `constraints.readonly_public_refs` whitelist roots.

    Trusts only the immutable `TaskConstraints.readonly_public_refs` list from a `TaskRevision`
    payload, requiring each admitted root to be an existing read-only path outside the filesystem
    root, current session, sibling sessions directory, and launch/agent working directories.
    """
    if not isinstance(payload, Mapping):
        return ()
    sub = payload.get("task_submission", payload)
    raw_constraints = sub.get("constraints") if isinstance(sub, Mapping) else None
    if not isinstance(raw_constraints, Mapping):
        return ()
    raw_refs = raw_constraints.get("readonly_public_refs")
    if not isinstance(raw_refs, list) or not raw_refs:
        return ()

    session_root = session_directory.expanduser().resolve()
    sessions_parent = session_root.parent
    launch_cwds = _read_session_launch_cwds(session_root, launch_cwd)
    roots: list[Path] = []
    seen: set[Path] = set()
    for entry in raw_refs:
        if not isinstance(entry, str):
            continue
        cleaned = entry.strip().strip("`'\"")
        if (
            not cleaned
            or "\n" in cleaned
            or "\r" in cleaned
            or "\x00" in cleaned
            or "://" in cleaned
            or is_foreign_os_path(cleaned)
        ):
            continue
        cand = safe_expanduser(cleaned)
        if cand is None or not cand.is_absolute():
            continue
        with suppress(OSError, ValueError):
            resolved = cand.resolve()
            if (
                not resolved.exists()
                or resolved == resolved.parent
                or resolved == session_root
                or resolved.is_relative_to(session_root)
                or session_root.is_relative_to(resolved)
                or (
                    sessions_parent != sessions_parent.parent
                    and (resolved == sessions_parent or resolved.is_relative_to(sessions_parent))
                )
                or any(
                    resolved == wd or resolved.is_relative_to(wd) or wd.is_relative_to(resolved)
                    for wd in launch_cwds
                )
                or not is_readonly_filesystem_path(resolved)
            ):
                continue
            if resolved not in seen:
                seen.add(resolved)
                roots.append(resolved)
    return tuple(roots)


def read_authorized_public_ref_roots(
    session_directory: Path,
    *,
    launch_cwd: Path | None = None,
) -> tuple[Path, ...]:
    """Read validated `constraints.readonly_public_refs` roots from immutable `runtime/task/revision_<N>.json`."""
    resolved_session = session_directory.expanduser().resolve()
    payload = read_latest_task_revision(resolved_session)
    return parse_authorized_public_ref_roots(
        payload,
        session_directory=resolved_session,
        launch_cwd=launch_cwd,
    )


def read_task_cadence_revisions(session_directory: Path) -> dict[str, int]:
    """Read `{cadence_field: latest_explicit_revision_number}` from `runtime/task/cadence_revisions.json`."""
    path = (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / TASK_DIR_NAME
        / TASK_CADENCE_REVISIONS_FILENAME
    )
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    for field_name in CADENCE_CONSTRAINT_FIELDS:
        val = raw.get(field_name)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
            out[field_name] = int(val)
    return out


def is_cadence_override_superseded(
    field_name: str,
    *,
    policy_revision: int,
    latest_revision: int,
    current_value: int | None,
    recorded_value: int | None,
    explicit_cadence_revisions: Mapping[str, int],
    has_recorded_revision: bool | None = None,
) -> bool:
    """Return `True` when a newer `TaskRevision` explicitly set or changed `field_name` past `policy_revision`."""
    if policy_revision <= 0 or latest_revision <= policy_revision:
        return False
    if explicit_cadence_revisions.get(field_name, 0) > policy_revision:
        return True
    has_recorded = (
        (recorded_value is not None)
        if has_recorded_revision is None
        else bool(has_recorded_revision)
    )
    return has_recorded and current_value != recorded_value


def resolve_exploration_cadence_policy(
    session_directory: Path,
    *,
    revision_payload: Mapping[str, object] | None = None,
    revision_number: int | None = None,
    checkpoint_data: Mapping[str, object] | None = None,
) -> ExplorationCadencePolicy:
    """Resolve active `ExplorationCadencePolicy` across `revision_<N>.json` and `checkpoint.json`.

    Single-owner precedence rule matching `ExperimentLeaseTable.sync_units_from_revision`:
      1. Base defaults come from the latest `TaskRevision` (`TaskSubmission.constraints`).
      2. Runtime overrides written by `Watchdog` into `<session>/runtime/workflow/checkpoint.json`
         take precedence at `exploration_policy_revision` and survive newer `TaskRevision` edits
         that only modify unrelated fields (such as budgets or role quotas), while any field
         explicitly changed by `Coordinator` in a newer `revision_<M>.json` supersedes the older
         override deterministically across both in-process workflows and cross-process readers.
    """
    resolved_dir = session_directory.expanduser().resolve()
    if revision_payload is None:
        latest_num, latest_payload = read_latest_task_revision_with_number(resolved_dir)
    else:
        latest_payload = revision_payload
        latest_num = (
            revision_number
            if revision_number is not None
            else read_latest_task_revision_with_number(resolved_dir)[0]
        )
    declared_now = parse_task_exploration_policy(
        latest_payload,
        session_directory=resolved_dir,
    )

    ckpt: Mapping[str, object]
    if checkpoint_data is not None:
        ckpt = checkpoint_data
    else:
        ckpt_path = (
            resolved_dir
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / "checkpoint.json"
        )
        loaded_ckpt: object = None
        if ckpt_path.is_file():
            try:
                loaded_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                loaded_ckpt = None
        ckpt = loaded_ckpt if isinstance(loaded_ckpt, Mapping) else {}

    raw_ovr_max = ckpt.get("max_inflight_syntheses_override")
    raw_ovr_gap = ckpt.get("min_non_merge_nodes_between_syntheses_override")
    raw_ovr_streak = ckpt.get("impasse_restudy_streak_override")
    raw_ovr_kb = ckpt.get("knowledge_curation_interval_override")
    raw_ovr_wd = ckpt.get("watchdog_reflection_interval_override")
    ovr_max = (
        int(raw_ovr_max)
        if isinstance(raw_ovr_max, int) and not isinstance(raw_ovr_max, bool) and raw_ovr_max >= 0
        else None
    )
    ovr_gap = (
        int(raw_ovr_gap)
        if isinstance(raw_ovr_gap, int) and not isinstance(raw_ovr_gap, bool) and raw_ovr_gap >= 0
        else None
    )
    ovr_streak = (
        int(raw_ovr_streak)
        if isinstance(raw_ovr_streak, int)
        and not isinstance(raw_ovr_streak, bool)
        and raw_ovr_streak >= 1
        else None
    )
    ovr_kb = (
        int(raw_ovr_kb)
        if isinstance(raw_ovr_kb, int) and not isinstance(raw_ovr_kb, bool) and raw_ovr_kb >= 0
        else None
    )
    ovr_wd = (
        int(raw_ovr_wd)
        if isinstance(raw_ovr_wd, int) and not isinstance(raw_ovr_wd, bool) and raw_ovr_wd >= 0
        else None
    )
    if (
        ovr_max is None
        and ovr_gap is None
        and ovr_streak is None
        and ovr_kb is None
        and ovr_wd is None
    ):
        return declared_now

    raw_policy_rev = ckpt.get("exploration_policy_revision")
    policy_rev = (
        int(raw_policy_rev)
        if isinstance(raw_policy_rev, int) and not isinstance(raw_policy_rev, bool)
        else 0
    )
    if policy_rev > 0 and latest_num > policy_rev:
        explicit_revs = read_task_cadence_revisions(resolved_dir)
        recorded_payload = read_task_revision_by_number(resolved_dir, policy_rev)
        declared_at_override = (
            parse_task_exploration_policy(recorded_payload, session_directory=resolved_dir)
            if recorded_payload is not None
            else None
        )
        if is_cadence_override_superseded(
            "max_inflight_syntheses",
            policy_revision=policy_rev,
            latest_revision=latest_num,
            current_value=declared_now.max_inflight_syntheses,
            recorded_value=(
                declared_at_override.max_inflight_syntheses
                if declared_at_override is not None
                else None
            ),
            explicit_cadence_revisions=explicit_revs,
        ):
            ovr_max = None
        if is_cadence_override_superseded(
            "min_non_merge_nodes_between_syntheses",
            policy_revision=policy_rev,
            latest_revision=latest_num,
            current_value=declared_now.min_non_merge_nodes_between_syntheses,
            recorded_value=(
                declared_at_override.min_non_merge_nodes_between_syntheses
                if declared_at_override is not None
                else None
            ),
            explicit_cadence_revisions=explicit_revs,
        ):
            ovr_gap = None
        if is_cadence_override_superseded(
            "impasse_restudy_streak",
            policy_revision=policy_rev,
            latest_revision=latest_num,
            current_value=declared_now.impasse_restudy_streak,
            recorded_value=(
                declared_at_override.impasse_restudy_streak
                if declared_at_override is not None
                else None
            ),
            explicit_cadence_revisions=explicit_revs,
        ):
            ovr_streak = None
        if is_cadence_override_superseded(
            "knowledge_curation_interval",
            policy_revision=policy_rev,
            latest_revision=latest_num,
            current_value=read_declared_knowledge_curation_interval(latest_payload),
            recorded_value=read_declared_knowledge_curation_interval(recorded_payload),
            explicit_cadence_revisions=explicit_revs,
            has_recorded_revision=recorded_payload is not None,
        ):
            ovr_kb = None
        if is_cadence_override_superseded(
            "watchdog_reflection_interval",
            policy_revision=policy_rev,
            latest_revision=latest_num,
            current_value=declared_now.watchdog_reflection_interval,
            recorded_value=(
                declared_at_override.watchdog_reflection_interval
                if declared_at_override is not None
                else None
            ),
            explicit_cadence_revisions=explicit_revs,
        ):
            ovr_wd = None

    eff_max = ovr_max if ovr_max is not None else declared_now.max_inflight_syntheses
    eff_gap = ovr_gap if ovr_gap is not None else declared_now.min_non_merge_nodes_between_syntheses
    eff_streak = ovr_streak if ovr_streak is not None else declared_now.impasse_restudy_streak
    eff_kb = ovr_kb if ovr_kb is not None else declared_now.knowledge_curation_interval
    eff_wd = ovr_wd if ovr_wd is not None else declared_now.watchdog_reflection_interval
    has_overrides = (
        (ovr_max is not None and ovr_max != declared_now.max_inflight_syntheses)
        or (ovr_gap is not None and ovr_gap != declared_now.min_non_merge_nodes_between_syntheses)
        or (ovr_streak is not None and ovr_streak != declared_now.impasse_restudy_streak)
        or (ovr_kb is not None and ovr_kb != declared_now.knowledge_curation_interval)
        or (ovr_wd is not None and ovr_wd != declared_now.watchdog_reflection_interval)
    )
    return ExplorationCadencePolicy(
        max_inflight_syntheses=eff_max,
        min_non_merge_nodes_between_syntheses=eff_gap,
        impasse_restudy_streak=eff_streak,
        knowledge_curation_interval=eff_kb,
        watchdog_reflection_interval=eff_wd,
        has_overrides=has_overrides,
    )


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


@dataclass(frozen=True, slots=True)
class KnowledgeCurationRequest:
    """Coalesced cross-process knowledge flush and blind-spot scouting request."""

    flush_unsettled_batch: bool = False
    scout_focuses: tuple[str, ...] = ()
    reason: str = ""

    @property
    def has_work(self) -> bool:
        """Return `True` when an immediate curation flush or at least one scout focus is queued."""
        return self.flush_unsettled_batch or bool(self.scout_focuses)


def knowledge_curation_requests_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/knowledge_curation_requests.json`."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / KNOWLEDGE_CURATION_REQUESTS_FILENAME
    )


def _read_knowledge_curation_request_file(queue_file: Path) -> KnowledgeCurationRequest:
    """Parse an existing `knowledge_curation_requests.json` file, returning an empty request on missing/corrupt data."""
    if not queue_file.is_file():
        return KnowledgeCurationRequest()
    try:
        raw = json.loads(queue_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return KnowledgeCurationRequest()
    if not isinstance(raw, Mapping):
        return KnowledgeCurationRequest()
    flush_flag = raw.get("flush_unsettled_batch") is True
    raw_focuses = raw.get("scout_focuses")
    focuses: list[str] = []
    if isinstance(raw_focuses, list):
        for entry in raw_focuses:
            if (
                isinstance(entry, str)
                and (cleaned := " ".join(entry.strip().split()))
                and cleaned not in focuses
            ):
                focuses.append(cleaned)
    raw_reason = raw.get("reason")
    reason = " ".join(raw_reason.strip().split()) if isinstance(raw_reason, str) else ""
    return KnowledgeCurationRequest(
        flush_unsettled_batch=flush_flag,
        scout_focuses=tuple(focuses),
        reason=reason,
    )


def enqueue_knowledge_curation_request(
    session_directory: Path,
    *,
    flush_unsettled_batch: bool = False,
    scout_focus: str | Sequence[str] | None = None,
    reason: str = "",
) -> Path | None:
    """Atomically coalesce a cross-process curation flush and/or `scout_focus` onto `session_directory`.

    Called by `RsiDefaultWorkflow.request_knowledge_curation_flush` when forwarding outer
    `Coordinator` or `Watchdog` requests into a managed `<inner_session>/` so the inner session's
    `sidecar-knowledge-live` curates and scouts directly into `<inner_session>/knowledge/`.
    """
    incoming_focuses: list[str] = []
    if isinstance(scout_focus, str):
        if cleaned := " ".join(scout_focus.strip().split()):
            incoming_focuses.append(cleaned)
    elif isinstance(scout_focus, Sequence):
        for item in scout_focus:
            if (
                isinstance(item, str)
                and (cleaned := " ".join(item.strip().split()))
                and cleaned not in incoming_focuses
            ):
                incoming_focuses.append(cleaned)
    if not flush_unsettled_batch and not incoming_focuses:
        return None

    queue_file = knowledge_curation_requests_path(session_directory)
    existing = _read_knowledge_curation_request_file(queue_file)
    merged_focuses = list(existing.scout_focuses)
    for foc in incoming_focuses:
        if foc not in merged_focuses:
            merged_focuses.append(foc)
    clean_reason = " ".join(reason.strip().split()) or existing.reason
    payload = {
        "flush_unsettled_batch": bool(existing.flush_unsettled_batch or flush_unsettled_batch),
        "scout_focuses": merged_focuses,
        "reason": clean_reason,
    }
    queue_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging_file = queue_file.with_name(f".{KNOWLEDGE_CURATION_REQUESTS_FILENAME}.tmp")
    write_private_text(staging_file, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    replace_path(staging_file, queue_file)
    return queue_file


def pop_knowledge_curation_request(session_directory: Path) -> KnowledgeCurationRequest | None:
    """Atomically read and unlink pending `<session>/runtime/workflow/knowledge_curation_requests.json`."""
    queue_file = knowledge_curation_requests_path(session_directory)
    if not queue_file.is_file():
        return None
    req = _read_knowledge_curation_request_file(queue_file)
    with suppress(OSError):
        queue_file.unlink(missing_ok=True)
    return req if req.has_work else None
