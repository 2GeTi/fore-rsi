# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared baseline comparison re-exports, catalog models, and Markdown cell formatting."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from forersi.agent_runtimes.account_profiles import QUOTA_RESET_ETA_RE, compact_reset_eta
from forersi.utils.math_text import contains_cjk
from forersi.workflow_runtimes.evaluation.metrics import (
    BASELINE_ID,
    AnchorDelta,
    AnchorGapSummary,
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    ParentComparisonSummary,
    ParentMetricAnchor,
    comparable_groups,
    comparison_baseline,
    comparison_key,
    compute_ancestors_map,
    evaluate_landmark_gaps,
    format_improvement_percent,
    format_landmark_number,
    group_measurements,
    improvement_percent,
    match_active_landmarks_for_key,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    AUTH_STOP_KEYWORDS,
    ROLLING_QUOTA_KEYWORDS,
    is_controlled_operator_stop_reason,
    is_parent_controlled_sidecar_stop_reason,
    parse_quota_stop_actor_and_model,
)

__all__ = [
    "BASELINE_ID",
    "AnchorDelta",
    "AnchorGapSummary",
    "CatalogMetricEntry",
    "ComparisonKey",
    "MeasuredBaseline",
    "Observation",
    "ParentComparisonSummary",
    "ParentMetricAnchor",
    "compact_report_cell",
    "comparable_groups",
    "comparison_baseline",
    "comparison_key",
    "compute_ancestors_map",
    "evaluate_landmark_gaps",
    "extract_unmatched_catalog_landmarks",
    "format_catalog_external_anchor_clauses",
    "format_catalog_metric_value",
    "format_catalog_unbeaten_streak",
    "format_improvement_percent",
    "format_landmark_number",
    "format_report_outcome",
    "group_measurements",
    "improvement_percent",
    "match_active_landmarks_for_key",
    "parse_catalog_entries",
    "relative_improvement_percent",
    "resolve_catalog_leader_ids",
    "resolve_parent_metric_anchors",
]


@dataclass(frozen=True, slots=True)
class CatalogMetricEntry:
    """Typed comparison-catalog entry shared by `report.md` and `exploration_map.md`."""

    condition: str
    metric: str
    unit: str
    direction: str
    baseline_value: object
    baseline_source: str | None
    best_value: object
    best_source: str | None
    best_vs_baseline: str | None
    settled_since_best: int
    mature_since_best: int
    best_reference_value: object
    best_reference_source: str | None
    best_reference_vs_baseline: str | None
    baseline_settled: bool = False
    is_canonical_series: bool = True
    scope: str = ""
    strongest_floor: Mapping[str, object] | None = None
    strongest_target: Mapping[str, object] | None = None
    best_vs_floor: Mapping[str, object] | None = None
    best_vs_target: Mapping[str, object] | None = None


def compact_report_cell(text: str, *, max_chars: int = 220) -> str:
    """Collapse whitespace and cap overview cells or brief lines cleanly at `max_chars`."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[: max(1, max_chars - 1)].rstrip()
    for sep in ("；", "。", "，", "; ", ". ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= max_chars * 2 // 3:
            cut = cut[: idx + (1 if sep in {"；", "。"} else 0)].rstrip(" ,;，；")
            break
    return f"{cut}…"


def parse_catalog_entries(
    catalog: Sequence[Mapping[str, object]],
) -> tuple[CatalogMetricEntry, ...]:
    """Normalize `ExplorationPool.comparison_catalog()` dicts into typed `CatalogMetricEntry` records."""

    def _as_int(v: object) -> int:
        return int(v) if isinstance(v, int | float | str) and v != "" else 0

    def _as_opt_str(v: object) -> str | None:
        return str(v) if v is not None else None

    def _as_map(v: object) -> Mapping[str, object] | None:
        return v if isinstance(v, Mapping) else None

    return tuple(
        CatalogMetricEntry(
            condition=str(raw.get("condition") or ""),
            metric=str(raw.get("metric") or ""),
            unit=str(raw.get("unit") or ""),
            direction=str(raw.get("direction") or "higher"),
            baseline_value=raw.get("baseline_value"),
            baseline_source=_as_opt_str(raw.get("baseline_source")),
            best_value=raw.get("best_value"),
            best_source=_as_opt_str(raw.get("best_source")),
            best_vs_baseline=str(raw["best_vs_baseline"]) if raw.get("best_vs_baseline") else None,
            settled_since_best=_as_int(raw.get("settled_since_best")),
            mature_since_best=_as_int(raw.get("mature_since_best")),
            best_reference_value=raw.get("best_reference_value"),
            best_reference_source=_as_opt_str(raw.get("best_reference_source")),
            best_reference_vs_baseline=(
                str(raw["best_reference_vs_baseline"])
                if raw.get("best_reference_vs_baseline")
                else None
            ),
            baseline_settled=bool(raw.get("baseline_settled")),
            is_canonical_series=bool(raw.get("is_canonical_series", True)),
            scope=str(raw.get("scope") or "").strip(),
            strongest_floor=_as_map(raw.get("strongest_floor")),
            strongest_target=_as_map(raw.get("strongest_target")),
            best_vs_floor=_as_map(raw.get("best_vs_floor")),
            best_vs_target=_as_map(raw.get("best_vs_target")),
        )
        for raw in catalog
        if "unmatched_external_landmarks" not in raw
    )


def extract_unmatched_catalog_landmarks(
    catalog: Sequence[Mapping[str, object]],
) -> tuple[Mapping[str, object], ...]:
    """Return active external landmarks from `catalog` that did not match a local metric series."""
    out: list[Mapping[str, object]] = []
    for raw in catalog:
        entries = raw.get("unmatched_external_landmarks")
        if isinstance(entries, Sequence) and not isinstance(entries, str | bytes):
            for entry in entries:
                if isinstance(entry, Mapping):
                    out.append(entry)
    return tuple(out)


def resolve_catalog_leader_ids(
    entries: Sequence[CatalogMetricEntry],
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(valid_leader_ids, reference_leader_ids)` excluding `#0` from `entries`."""
    valid_leaders = {
        norm
        for e in entries
        if e.best_source and (norm := e.best_source.strip().lstrip("#")) and norm != BASELINE_ID
    }
    ref_leaders = {
        norm
        for e in entries
        if e.best_reference_source
        and (norm := e.best_reference_source.strip().lstrip("#"))
        and norm != BASELINE_ID
        and norm not in valid_leaders
    }
    return frozenset(valid_leaders), frozenset(ref_leaders)


def format_catalog_unbeaten_streak(
    settled_since_best: int,
    mature_since_best: int,
    *,
    is_zh: bool,
    style: str = "report",
) -> str:
    """Format localized unbeaten-streak notes when a metric leader holds for `>= 3` settled nodes."""
    if settled_since_best < 3:
        return ""
    if is_zh:
        return (
            f"此后 {settled_since_best} 个结项、{mature_since_best} 个成熟节点未刷新"
            if mature_since_best > 0
            else f"此后 {settled_since_best} 个结项节点未刷新"
        )
    if style == "brief":
        mature_part = f", {mature_since_best} mature" if mature_since_best > 0 else ""
        return f"unbeaten across {settled_since_best} subsequent settled nodes{mature_part}"
    return (
        f"unbeaten for {settled_since_best} settled / {mature_since_best} mature nodes"
        if mature_since_best > 0
        else f"unbeaten for {settled_since_best} nodes"
    )


def format_catalog_metric_value(value: object) -> str:
    """Format a catalog metric scalar cleanly via `format_landmark_number` when numeric."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return format_landmark_number(float(value))
    return str(value)


def format_report_outcome(outcome: str | None, *, is_zh: bool) -> str | None:
    """Clean and localize runtime pause/stop messages for `report.md` and `exploration_map.md`."""
    if outcome is None or not (cleaned := " ".join(outcome.split())):
        return None
    if not is_zh:
        deduped = re.sub(
            r"^Paused by user request:\s*(Paused\b.*)$", r"\1", cleaned, flags=re.IGNORECASE
        )
        return deduped if deduped != cleaned else outcome.strip()
    if contains_cjk(cleaned):
        return outcome.strip()
    lower = cleaned.lower()
    if is_parent_controlled_sidecar_stop_reason(cleaned):
        return "伴随子工作流已随父会话受控停用，检查点已保存。"
    if lower.startswith(("stopped by user", "stopped from ui")):
        return "已手动停止会话。"
    if is_controlled_operator_stop_reason(cleaned):
        return "已按用户请求暂停，检查点已保存。"
    if lower.startswith("workflow paused before completion"):
        return "会话在完成前已暂停，检查点已保存，可运行 `forersi resume` 继续。"
    if "per-harness budget reached" in lower or any(k in lower for k in ROLLING_QUOTA_KEYWORDS):
        _, model_name = parse_quota_stop_actor_and_model(cleaned)
        eta_m = QUOTA_RESET_ETA_RE.search(cleaned)
        eta_note = f"（预计 {compact_reset_eta(eta_m.group(1))} 后重置）" if eta_m else ""
        prefix = f"{model_name} 模型额度已用尽" if model_name else "当前模型额度已用尽"
        return (
            f"{prefix}{eta_note}，检查点已保存，额度恢复或切换模型后可运行 `forersi resume` 继续。"
        )
    if any(k in lower for k in AUTH_STOP_KEYWORDS):
        return "当前运行后端需要完成登录授权，登录后可运行 `forersi resume` 从断点恢复。"
    if any(k in lower for k in ("time budget", "time limit", "deadline")):
        return "已达到设定的运行时长上限，会话已保存并暂停。"
    if any(k in lower for k in ("cost budget", "token budget", "budget reached")):
        return "已达到设定的费用或 Token 预算上限，会话已保存并暂停。"
    return f"运行暂停：{cleaned}"


def format_catalog_external_anchor_clauses(entry: CatalogMetricEntry, *, is_zh: bool) -> list[str]:
    """Format concise floor and target gap clauses for `entry`."""
    clauses: list[str] = []
    for delta_map, raw_anchor, zh_role, en_role in (
        (entry.best_vs_floor, entry.strongest_floor, "外部基线", "Floor"),
        (entry.best_vs_target, entry.strongest_target, "目标参考", "Target"),
    ):
        role = zh_role if is_zh else en_role
        if delta_map is not None:
            if clause := _format_compact_anchor_delta(delta_map, role_prefix=role, is_zh=is_zh):
                clauses.append(clause)
        elif raw_anchor is not None:
            lbl = str(raw_anchor.get("label") or "").strip()
            val = format_catalog_metric_value(raw_anchor.get("value"))
            clauses.append(f"{role} {lbl}（{val}）" if is_zh else f"{role} {lbl} ({val})")
    return clauses


def _format_compact_anchor_delta(
    delta_payload: Mapping[str, object], *, role_prefix: str, is_zh: bool
) -> str:
    label = str(delta_payload.get("label") or "").strip()
    anchor_val = delta_payload.get("anchor_value")
    signed_delta = delta_payload.get("signed_delta")
    rel_pct = delta_payload.get("relative_vs_anchor_pct")
    verdict = str(delta_payload.get("verdict") or "").strip().upper()
    if not label or anchor_val is None or not isinstance(signed_delta, int | float):
        fb = str(delta_payload.get("summary_zh" if is_zh else "summary") or "").strip()
        return f"{role_prefix} {fb}".strip() if fb else ""

    anchor_txt = format_catalog_metric_value(anchor_val)
    delta_txt = format_landmark_number(abs(float(signed_delta)), signed=False)
    pct_txt = (
        ("0%" if abs(float(rel_pct)) < 0.005 else f"{float(rel_pct):+.2f}%")
        if isinstance(rel_pct, int | float)
        else ""
    )
    if is_zh:
        verb = {"BEAT": "领先", "MATCHED": "持平", "BEHIND": "落后"}.get(verdict, "尚差")
        status = (
            "持平"
            if verdict == "MATCHED"
            else (f"{verb} {delta_txt}（{pct_txt}）" if pct_txt else f"{verb} {delta_txt}")
        )
        return f"{role_prefix} {label}（{anchor_txt}）：{status}"
    if verdict == "MATCHED":
        status = "matched"
    else:
        tail = {"BEAT": f"ahead by {delta_txt}", "BEHIND": f"{delta_txt} behind"}.get(
            verdict, f"{delta_txt} away"
        )
        status = f"{tail} ({pct_txt})" if pct_txt else tail
    return f"{role_prefix} {label} ({anchor_txt}): {status}"
