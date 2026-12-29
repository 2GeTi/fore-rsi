# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display status badges, colors, model labels, and English/Chinese UI translations."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal

from rich.cells import cell_len
from rich.text import Text

from forersi.agent_runtimes.account_profiles import (
    extract_quota_reset_hint,
    match_seat_assignment,
    normalize_member_base_seat,
)
from forersi.agent_runtimes.usage.saved_transcript import normalize_model_and_effort
from forersi.agent_runtimes.usage.store import (
    infer_role_name,
    localize_role_noun,
    split_member_reference,
)
from forersi.agent_runtimes.usage.summary import format_usd
from forersi.config import UiLanguage
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    comparison_key,
    improvement_percent,
    relative_improvement_percent,
)
from forersi.utils.math_text import contains_cjk
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationItemStatus,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    AUTH_STOP_KEYWORDS,
    QUOTA_AUTO_RESUME_GRACE_SECONDS,
    ROLLING_QUOTA_KEYWORDS,
    format_compact_eta_seconds,
    is_controlled_operator_stop_reason,
    parse_quota_stop_actor_and_model,
)

__all__ = [
    "ACTIVE_STATUSES",
    "COLOR_AMBER",
    "COLOR_BLUE",
    "COLOR_GREEN",
    "COLOR_LAVENDER",
    "COLOR_LIME",
    "COLOR_ROSE",
    "COLOR_SKY",
    "COLOR_SLATE",
    "STATUS_STYLES",
    "DisplayStatus",
    "GainTier",
    "LiveItemSubphase",
    "PauseDiagnostic",
    "classify_measurement_gain",
    "clean_model_label",
    "collect_session_account_peer_labels",
    "compact_author_badge",
    "compact_metric_unit",
    "compact_model_badge",
    "compact_node_owner_badge",
    "compact_provisional_owner_badge",
    "display_harness_badge",
    "format_compact_account_handle",
    "format_model_effort_badge",
    "gain_tier",
    "gain_tier_styles",
    "is_multi_account_session",
    "localize_knowledge_category",
    "localize_system_summary",
    "localize_workgroup_name",
    "measurement_parent_gains",
    "provisional_step_label",
    "resolve_member_account_label",
    "resolve_node_agent_role",
    "resolve_node_display_color",
    "resolve_node_role_account",
    "resolve_node_role_model",
    "summarize_pause_reason",
    "translate",
]

type DisplayStatus = ExplorationItemStatus | Literal["blocked"]
type LiveItemSubphase = Literal[
    "reviewing",
    "queued_for_review",
    "awaiting_conclusion",
    "awaiting_closeout",
    "monitoring_inner",
    "awaiting_instruction",
    "awaiting_quota",
    "awaiting_auth",
    "awaiting_slot",
]
type GainTier = Literal["parent", "baseline_only", "parent_only", "regressed", "neutral"]
type PauseKind = Literal[
    "quota",
    "auth",
    "budget",
    "deadline",
    "spend_pause",
    "condition",
    "operator",
    "fault",
    "completed",
]


@dataclass(frozen=True, slots=True)
class PauseDiagnostic:
    """Human-readable diagnosis and recovery guidance when a session is paused or stopped."""

    kind: PauseKind
    sidebar_token: str
    short_masthead: str
    title: str
    detail: str
    toast: str
    exhausted_model: str | None = None
    reset_eta: str | None = None
    quota_reset_due: bool = False
    auto_resume_ready: bool = False
    full_detail: str = ""
    actor_member: str | None = None
    has_more_detail: bool = False

    @property
    def accent_color(self) -> str:
        """Return semantic border/headline color matching `self.kind` and quota readiness."""
        if self.kind == "fault":
            return COLOR_ROSE
        if self.kind == "quota" and self.quota_reset_due:
            return COLOR_GREEN
        if self.kind == "spend_pause":
            return COLOR_SKY
        if self.kind in ("quota", "auth", "budget", "deadline"):
            return COLOR_AMBER
        return COLOR_SLATE

    @property
    def glyph(self) -> str:
        """Return single-cell leading status glyph (`●`, `■`, `‖`, or `!`)."""
        if self.kind == "quota" and self.quota_reset_due:
            return "●"
        if self.kind == "spend_pause":
            return "‖"
        return "■" if self.kind in ("budget", "deadline") else "!"


COLOR_BLUE = "#2f6fed"
COLOR_SKY = "#0891b2"
COLOR_GREEN = "#16a34a"
COLOR_LIME = "#65a30d"
COLOR_AMBER = "#c27803"
COLOR_ROSE = "#e11d48"
COLOR_LAVENDER = "#7c3aed"
COLOR_SLATE = "#64748b"

ACTIVE_STATUSES: frozenset[DisplayStatus] = frozenset(
    {
        "pending_confirmation",
        "approved",
        "exploring",
        "experimenting",
    }
)

STATUS_STYLES: dict[DisplayStatus, tuple[str, str]] = {
    "pending_confirmation": ("Queued for review", COLOR_SKY),
    "approved": ("Approved", COLOR_GREEN),
    "rejected": ("Rejected", "default"),
    "exploring": ("Exploring", COLOR_BLUE),
    "queued_for_experiment": ("Queued for experiment", COLOR_AMBER),
    "experimenting": ("Experimenting", COLOR_SKY),
    "blocked": ("Blocked", COLOR_LAVENDER),
    "retired": ("Not adopted", "default"),
    "mature": ("Mature", COLOR_GREEN),
}

WORKGROUP_NAMES_ZH: dict[str, str] = {
    "global": "全局",
    "explorers": "探索组",
    "experimenters": "实验组",
    "checkers": "审查组",
    "watchdogs": "巡检组",
    "auditors": "稽核组",
    "verifiers": "核验组",
    "supervisors": "监督组",
    "maintainers": "维护组",
    "designers": "设计组",
    "knowledge": "知识组",
    "knowledges": "知识组",
}

WORKGROUP_NAMES_EN: dict[str, str] = {
    "global": "Global",
    "explorers": "Explorers",
    "experimenters": "Experimenters",
    "checkers": "Checkers",
    "watchdogs": "Watchdogs",
    "auditors": "Auditors",
    "verifiers": "Verifiers",
    "supervisors": "Supervisors",
    "maintainers": "Maintainers",
    "designers": "Designers",
    "knowledge": "Knowledge",
    "knowledges": "Knowledge",
}

KNOWLEDGE_CATEGORIES_ZH: dict[str, str] = {
    "evaluation": "评测与实验基建",
    "speculative decoding": "投机解码",
    "speculative-decoding": "投机解码",
    "attention and kda": "注意力与线性注意力",
    "attention-and-kda": "注意力与线性注意力",
    "disaggregated 1p2d": "1P2D 分离式推理",
    "disaggregated-1p2d": "1P2D 分离式推理",
    "moe and ep": "MoE 与专家并行",
    "moe-and-ep": "MoE 与专家并行",
    "memory and kv cache": "显存与 KV 缓存",
    "memory-and-kv-cache": "显存与 KV 缓存",
    "quantization": "量化与数值精度",
    "parallelism": "分布式与并行策略",
    "scheduling": "批调度与流水线",
    "communication": "跨卡与跨机通信",
    "profiling": "性能剖析与诊断",
    "compilation": "图捕获与编译优化",
    "engineering": "工程与代码演进",
    "architecture": "架构设计",
    "kernels": "算子与内核",
    "workflow": "工作流机制",
    "optimization": "性能优化",
    "algorithms": "算法与数学结构",
    "systems": "系统与运行时",
}

MODEL_BADGE_ALIASES: dict[str, str] = {
    "gemini-4-neon": "neon",
    "gemini-4-hydrogen": "hydrogen",
    "gemini-4-carbon": "carbon",
    "claude-opus-4-6": "opus-4.6",
    "claude-4.6-opus": "opus-4.6",
    "claude-sonnet-4-6": "sonnet-4.6",
    "claude-4.6-sonnet": "sonnet-4.6",
    "claude-haiku-4-5": "haiku-4.5",
    "gemini-3.1-pro-preview": "gemini-3.1-pro",
    "gemini-3-flash-preview": "gemini-3-flash",
}

AUTHOR_STEM_ALIASES: dict[str, str] = {
    "explorer": "exp",
    "explorers": "exp",
    "experimenter": "eval",
    "experimenters": "eval",
    "coordinator": "coord",
    "supervisor": "sup",
    "supervisors": "sup",
    "watchdog": "wd",
    "watchdogs": "wd",
    "checker": "chk",
    "checkers": "chk",
    "maintainer": "maint",
    "maintainers": "maint",
    "auditor": "aud",
    "auditors": "aud",
    "verifier": "ver",
    "verifiers": "ver",
    "designer": "des",
    "designers": "des",
    "knowledge": "kb",
    "knowledges": "kb",
}

BASELINE_SNAPSHOT_SUMMARY_RE = re.compile(r"^Baseline workflow snapshot \((.+)\)\.?$")
DEPLOYED_INNER_SUMMARY_RE = re.compile(r"^Deployed onto inner session `?([^`.]+?)`?\.?$")
AUDITING_NODES_SUMMARY_RE = re.compile(r"^Auditing (\d+) node\(s\) in `?([^`.]+?)`?\.?$")
MEMBER_INDEX_SUFFIX_RE = re.compile(r"^(.+?)((?:[-_]\d+)+)$")
AUTO_WORKGROUP_RE = re.compile(r"^workgroup-\d+$")
_FAULT_BRANCH_SPLIT_RE = re.compile(r"(?m)^(?=\[\d+/\d+\]\s)")
ACTOR_MEMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])([a-z][a-z0-9_-]{1,31})/([a-z][a-z0-9_]*(?:-\d+)*)(?![A-Za-z0-9_./-])"
)


def measurement_parent_gains(
    item: ExplorationItem,
    measurement: ExperimentMetricResult,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
    allow_reference: bool = False,
) -> list[float]:
    """Return percentage deltas comparing `measurement` against the nearest measured ancestor on each parent branch."""
    key = comparison_key(measurement)
    allowed_statuses = ("valid", "reference") if allow_reference else ("valid",)
    gains: list[float] = []
    seen_roots: set[str] = set()
    for direct_pid in dict.fromkeys(item.parent_exploration_ids):
        control = next((c for c in measurement.parents if c.exploration_id == direct_pid), None)
        if control is not None:
            delta = relative_improvement_percent(
                measurement, control.value, allow_reference=allow_reference
            )
            if delta is not None:
                gains.append(delta)
            continue
        queue = [direct_pid]
        visited: set[str] = set()
        while queue:
            pid = queue.pop(0)
            if pid in visited:
                continue
            visited.add(pid)
            ref_value: float | None = None
            if pid == BASELINE_ID:
                if (base := baselines.get(key)) is not None:
                    ref_value = base.value
            elif (anc_item := items_by_id.get(pid)) is not None:
                matched = next(
                    (
                        m
                        for m in anc_item.measurements
                        if comparison_key(m) == key
                        and m.status in allowed_statuses
                        and m.value is not None
                    ),
                    None,
                )
                if matched is not None:
                    ref_value = matched.value
                else:
                    queue.extend(anc_item.parent_exploration_ids)
            if ref_value is not None and pid not in seen_roots:
                seen_roots.add(pid)
                delta = relative_improvement_percent(
                    measurement, ref_value, allow_reference=allow_reference
                )
                if delta is not None:
                    gains.append(delta)
    return gains


def classify_measurement_gain(
    item: ExplorationItem,
    measurement: ExperimentMetricResult,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
) -> GainTier:
    """Classify an official measurement by its net delta over the strongest measured parent branch."""
    if (
        item.exploration_id == BASELINE_ID
        or measurement.status != "valid"
        or measurement.value is None
    ):
        return "neutral"
    base_gain = improvement_percent(measurement, baselines.get(comparison_key(measurement)))
    parent_gains = measurement_parent_gains(
        item, measurement, baselines=baselines, items_by_id=items_by_id
    )
    return gain_tier(min(parent_gains) if parent_gains else base_gain, base_gain)


def gain_tier(primary_gain: float | None, baseline_gain: float | None) -> GainTier:
    """Classify a delta led by `primary_gain` (vs the strongest measured parent, else `#0`).

    A real drop against the strongest parent is a regression even while ancestors keep the node
    above `#0`; `#0` only decides rows that stay flat against their parent (`baseline_only` above
    `#0`) and flags forward steps that still trail `#0` (`parent_only`).
    """
    lost_base = baseline_gain is not None and baseline_gain < -0.05
    if primary_gain is not None and primary_gain > 0.05:
        return "parent_only" if lost_base else "parent"
    if primary_gain is not None and primary_gain < -0.05:
        return "regressed"
    if baseline_gain is not None and baseline_gain > 0.05:
        return "baseline_only"
    return "regressed" if lost_base else "neutral"


def gain_tier_styles(tier: GainTier, *, is_reference: bool) -> tuple[str, str]:
    """Return `(value_style, delta_style)` for a row whose shown delta produced `tier`.

    Speaks the legend's language (green improved, amber screen reference, rose regressed): screen
    rows keep amber values so they never pass for official evaluations and turn only their delta
    rose on a drop, while official rows color the whole line, with sky marking finished official
    runs that stay flat or have nothing to compare against.
    """
    if is_reference:
        if tier in ("parent", "parent_only"):
            return COLOR_AMBER, f"bold {COLOR_AMBER}"
        return COLOR_AMBER, (COLOR_ROSE if tier == "regressed" else COLOR_AMBER)
    if tier in ("parent", "parent_only"):
        return COLOR_GREEN, f"bold {COLOR_GREEN}"
    if tier == "baseline_only":
        return COLOR_LIME, COLOR_LIME
    if tier == "regressed":
        return COLOR_ROSE, COLOR_ROSE
    return COLOR_SKY, COLOR_SKY


def resolve_node_display_color(
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
) -> str:
    """Resolve card/badge color strictly from lifecycle adoption status (`COLOR_GREEN`/`COLOR_LIME` only when adopted)."""
    if item is None or status is None:
        return "default"
    if item.exploration_id == BASELINE_ID and status in ("mature", "approved"):
        return "default"
    if status not in ("mature", "approved"):
        return STATUS_STYLES[status][1]

    valid_all = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    if not valid_all:
        return COLOR_GREEN

    adopted = set(item.adopted_conditions)
    scoped = [m for m in valid_all if not adopted or m.condition in adopted]
    candidates = scoped or valid_all
    tiers = {
        classify_measurement_gain(item, m, baselines=baselines, items_by_id=items_by_id)
        for m in candidates
    }
    if "parent" in tiers:
        return COLOR_GREEN
    if "baseline_only" in tiers or "parent_only" in tiers:
        return COLOR_LIME
    return "default"


def translate(text: str, language: UiLanguage) -> str:
    """Return the localized UI string for `text` in `language` (`"en"` or `"zh"`).

    Called via `WorkProgressApp.tr()` across `app`, `details`, and `exploration_graph`. English
    keys serve as the canonical source text and pass through unchanged when `language == "en"` or
    when a key is not present in `ZH_TRANSLATIONS`.
    """
    if language == "zh":
        return ZH_TRANSLATIONS.get(text, text)
    return text


def compact_metric_unit(unit: str) -> str:
    """Shorten verbose unit strings (`tokens/s` -> `tok/s`, `ms/token` -> `ms/tok`) for compact UI."""
    return (
        unit.strip()
        .replace("tokens/s", "tok/s")
        .replace("token/s", "tok/s")
        .replace("ms/token", "ms/tok")
    )


def format_model_effort_badge(
    raw_model: str | None,
    raw_effort: str | None = None,
    *,
    max_cells: int | None = None,
) -> str:
    """Format `model  effort` without duplicate effort tokens, compacting cleanly when tight."""
    model, effort = normalize_model_and_effort(raw_model, raw_effort)
    if not model and not effort:
        return ""
    if not model:
        return effort if max_cells is None else _truncate_badge_cells(effort, max_cells)
    full = f"{model}  {effort}" if effort else model
    if max_cells is None or cell_len(full) <= max_cells:
        return full
    single_gap = f"{model} {effort}" if effort else model
    if cell_len(single_gap) <= max_cells:
        return single_gap
    short_model = compact_model_badge(model, max_cells=max_cells)
    for sep in ("  ", " "):
        cand = f"{short_model}{sep}{effort}" if effort else short_model
        if cell_len(cand) <= max_cells:
            return cand
    compact = f"{short_model} {effort}" if effort else short_model
    return _truncate_badge_cells(compact, max_cells)


def localize_workgroup_name(
    workgroup: str,
    language: UiLanguage,
    *,
    role: str | None = None,
) -> str:
    """Return a clean human workgroup label (`探索组` in Chinese, `Explorers` in English)."""
    cleaned = workgroup.strip()
    if not cleaned:
        return ""
    if "/" in cleaned:
        prefix, tail = cleaned.rsplit("/", 1)
        return f"{prefix}/{localize_workgroup_name(tail, language, role=role)}"
    if role and AUTO_WORKGROUP_RE.match(cleaned):
        cleaned = f"{role.lower()}s"
    lower = cleaned.lower()
    if language == "zh":
        if zh := WORKGROUP_NAMES_ZH.get(lower):
            return zh
        role_raw = role or infer_role_name(lower.rstrip("s"), {})
        tr_role = translate(role_raw, language)
        if tr_role != role_raw:
            return f"{tr_role}组"
        return cleaned
    return WORKGROUP_NAMES_EN.get(lower, cleaned)


KNOWLEDGE_CATEGORIES_EN: dict[str, str] = {
    "attention and kda": "Attention and KDA",
    "attention-and-kda": "Attention and KDA",
    "disaggregated 1p2d": "Disaggregated 1P2D",
    "disaggregated-1p2d": "Disaggregated 1P2D",
    "moe and ep": "MoE and EP",
    "moe-and-ep": "MoE and EP",
    "memory and kv cache": "Memory and KV Cache",
    "memory-and-kv-cache": "Memory and KV Cache",
}


def localize_knowledge_category(category_title: str, language: UiLanguage) -> str:
    """Localize or acronym-polish `knowledge/` category folder titles across EN/ZH."""
    cleaned = category_title.strip()
    if not cleaned:
        return cleaned
    key = cleaned.lower()
    if language == "zh":
        return KNOWLEDGE_CATEGORIES_ZH.get(key, cleaned)
    return KNOWLEDGE_CATEGORIES_EN.get(key, cleaned)


def localize_system_summary(text: str, language: UiLanguage) -> str:
    """Localize built-in runtime node summaries (`Baseline workflow snapshot`, `Deployed onto...`)."""
    if language != "zh" or not text:
        return text
    stripped = text.strip()
    if stripped == "Registered starting workflow baseline #0.":
        return "已登记初始工作流基线 #0。"
    if match := BASELINE_SNAPSHOT_SUMMARY_RE.match(stripped):
        return f"基线工作流快照（{match.group(1)}）。"
    if match := DEPLOYED_INNER_SUMMARY_RE.match(stripped):
        return f"已部署至内层会话 `{match.group(1)}`。"
    if match := AUDITING_NODES_SUMMARY_RE.match(stripped):
        return f"正在审查 `{match.group(2)}` 中的 {match.group(1)} 个节点。"
    return text


def compact_node_owner_badge(
    app: Any,
    item: ExplorationItem | None,
    *,
    max_cells: int = 28,
    include_account: bool = False,
) -> str:
    """Format a workflow-neutral `author [@account] model` badge (`explorer-1 @shiwe…0311 carbon`)."""
    raw_acct = ""
    peers: Sequence[str] = ()
    if include_account and is_multi_account_session(app):
        raw_acct = resolve_node_role_account(app, item, "explorer")
        if raw_acct:
            peers = collect_session_account_peer_labels(app)
    return _format_owner_model_badge(
        resolve_node_author_name(item),
        resolve_node_role_model(app, item, "explorer"),
        max_cells=max_cells,
        raw_account=raw_acct,
        peer_labels=peers,
    )


def compact_provisional_owner_badge(
    agent_name: str,
    raw_model: str | None,
    *,
    max_cells: int = 28,
) -> str:
    """Format a space-separated `<seat>  <model>` badge (`explorer-7  carbon`) without middle dots."""
    _, bare_agent = split_member_reference(agent_name)
    return _format_owner_model_badge(
        (bare_agent or agent_name).strip(),
        raw_model,
        max_cells=max_cells,
    )


def _format_owner_model_badge(
    author: str,
    raw_model: str | None,
    *,
    max_cells: int = 28,
    raw_account: str = "",
    peer_labels: Sequence[str] = (),
) -> str:
    """Format a cell-width-bounded `<author> [@account] <model>` badge using semantic role stem aliases."""
    if max_cells <= 0:
        return ""
    model_tag = compact_model_badge(raw_model, max_cells=min(16, max(6, max_cells)))
    acct_chip = (
        format_compact_account_handle(
            raw_account,
            max_cells=min(15, max(8, max_cells // 2)),
            peer_labels=peer_labels,
        )
        if raw_account
        else ""
    )
    author_with_acct = f"{author} {acct_chip}".strip() if acct_chip else author
    if author_with_acct and model_tag:
        for sep in ("  ", " "):
            full = f"{author_with_acct}{sep}{model_tag}"
            if cell_len(full) <= max_cells:
                return full
        semantic_base = _semantic_short_author(author) if author else ""
        semantic_author = f"{semantic_base} {acct_chip}".strip() if acct_chip else semantic_base
        if semantic_author != author_with_acct:
            for sep in ("  ", " "):
                cand = f"{semantic_author}{sep}{model_tag}"
                if cell_len(cand) <= max_cells:
                    return cand
        if acct_chip and author and max_cells >= 16:
            tight_acct = format_compact_account_handle(
                raw_account,
                max_cells=max(
                    8, min(11, max_cells - cell_len(semantic_base) - cell_len(model_tag) - 2)
                ),
                peer_labels=peer_labels,
            )
            if tight_acct:
                cand_tight = f"{semantic_base} {tight_acct} {model_tag}"
                if cell_len(cand_tight) <= max_cells:
                    return cand_tight
        if max_cells >= 9:
            author_ref = semantic_base if cell_len(semantic_base) < cell_len(author) else author
            min_author = min(cell_len(author_ref), 5)
            model_budget = min(cell_len(model_tag), max(4, max_cells - 1 - min_author))
            short_model = compact_model_badge(raw_model, max_cells=model_budget)
            author_budget = max(3, max_cells - 1 - cell_len(short_model))
            short_author = compact_author_badge(author, max_cells=author_budget)
            if (
                short_author
                and short_model
                and cell_len(f"{short_author} {short_model}") <= max_cells
            ):
                return f"{short_author} {short_model}"
        if cell_len(semantic_base) <= max_cells:
            return semantic_base
        return compact_author_badge(author, max_cells=max_cells)
    if author_with_acct:
        if cell_len(author_with_acct) <= max_cells:
            return author_with_acct
        return compact_author_badge(author, max_cells=max_cells)
    if model_tag:
        return compact_model_badge(raw_model, max_cells=max_cells)
    return ""


def format_compact_account_handle(
    raw_label: str | None,
    *,
    max_cells: int = 16,
    peer_labels: Sequence[str] = (),
) -> str:
    """Format an `@account` badge preserving distinguishing tails on shared-prefix emails.

    Keeps full `@local` stems whenever they fit `max_cells` (for example `@shiweijie0311` vs
    `@shiweijie266`), and falls back to peer-aware suffix-preserving middle ellipsis
    (`@shiwe…0311`, `@shiwei…266`, `@silvwr…944`) without dangling punctuation or wide-glyph overflow.
    """
    cleaned = (raw_label or "").strip()
    if not cleaned or max_cells < 4:
        return ""
    if cleaned.startswith("API "):
        key_body = cleaned.removeprefix("API ").strip()
        full_api = f"API {key_body}" if key_body else "API"
        if cell_len(full_api) <= max_cells:
            return full_api
        tail = key_body[-4:] if len(key_body) >= 4 else key_body
        short_api = f"key…{tail}" if tail else "API"
        return (
            short_api
            if cell_len(short_api) <= max_cells
            else _truncate_badge_cells(short_api, max_cells)
        )

    stripped_self = cleaned.lstrip("@")
    local_part, has_at, domain_part = stripped_self.partition("@")
    peers = [
        p.strip().lstrip("@")
        for p in peer_labels
        if p and p.strip() and p.strip().lstrip("@").lower() != stripped_self.lower()
    ]
    same_local_diff_domain = bool(
        has_at
        and local_part
        and domain_part
        and any(
            p_has_at
            and p_local.lower() == local_part.lower()
            and p_dom.lower() != domain_part.lower()
            for p_local, p_has_at, p_dom in (peer.partition("@") for peer in peers)
        )
    )
    if same_local_diff_domain:
        dom_head = domain_part.split(".", 1)[0] or domain_part
        stem = f"{local_part}@{dom_head}"
        prefix_at = ""
    else:
        stem = local_part if (has_at and local_part) else stripped_self
        prefix_at = "@"

    full_badge = f"{prefix_at}{stem}"
    if cell_len(full_badge) <= max_cells:
        return full_badge

    budget = max_cells - len(prefix_at)
    if budget <= 3:
        return _truncate_badge_cells(full_badge, max_cells)

    # Measure trailing digits and shared-prefix divergence against sibling accounts in the pool.
    trailing_digits = 0
    for ch in reversed(stem):
        if ch.isdigit():
            trailing_digits += 1
        else:
            break
    peer_stems = [
        (p.partition("@")[0] if ("@" in p and not same_local_diff_domain) else p) for p in peers
    ]
    max_diverge_tail = 0
    stem_low = stem.lower()
    for p_stem in peer_stems:
        p_low = p_stem.lower()
        common_len = 0
        for a_ch, b_ch in zip(stem_low, p_low, strict=False):
            if a_ch != b_ch:
                break
            common_len += 1
        if common_len >= 3 and common_len < len(stem):
            max_diverge_tail = max(max_diverge_tail, len(stem) - common_len)

    if trailing_digits == 0 and max_diverge_tail == 0 and cell_len(full_badge) - max_cells <= 2:
        return _truncate_badge_cells(full_badge, max_cells)

    desired_tail = max(trailing_digits, max_diverge_tail, min(3, budget // 3))
    max_tail_budget = max(2, budget - 3)
    keep_tail_cells = min(max_tail_budget, max(2, desired_tail)) if budget >= 5 else 1
    tail_str = _take_suffix_by_cells(stem, keep_tail_cells).lstrip("._-/ ")
    if not tail_str:
        tail_str = _take_suffix_by_cells(stem, max(1, keep_tail_cells))

    head_budget = max(1, budget - 1 - cell_len(tail_str))
    head_str = _take_prefix_by_cells(stem, head_budget).rstrip("._-/ ")
    if not head_str:
        head_str = _take_prefix_by_cells(stem, max(1, head_budget))

    candidate = f"{prefix_at}{head_str}…{tail_str}"
    if cell_len(candidate) <= max_cells:
        return candidate
    return _truncate_badge_cells(candidate, max_cells)


def _take_prefix_by_cells(text: str, max_cells: int) -> str:
    """Return the longest prefix of `text` fitting within `max_cells` terminal columns."""
    out: list[str] = []
    used = 0
    for ch in text:
        w = cell_len(ch)
        if used + w > max_cells:
            break
        out.append(ch)
        used += w
    return "".join(out)


def _take_suffix_by_cells(text: str, max_cells: int) -> str:
    """Return the longest suffix of `text` fitting within `max_cells` terminal columns."""
    out: list[str] = []
    used = 0
    for ch in reversed(text):
        w = cell_len(ch)
        if used + w > max_cells:
            break
        out.append(ch)
        used += w
    out.reverse()
    return "".join(out)


def _snapshot_field(app: Any, name: str) -> Any:
    """Read immutable snapshot attribute `name` from `app.view.snapshot`."""
    view = getattr(app, "view", None)
    snapshot = getattr(view, "snapshot", None) if view is not None else None
    return getattr(snapshot, name, None)


def is_multi_account_session(app: Any) -> bool:
    """Return `True` when `app`'s viewed session uses a 2+ account pool or multiple bound profiles."""
    team_snapshot = _snapshot_field(app, "team_snapshot")
    if team_snapshot is None:
        return False
    oauth_pools = getattr(team_snapshot, "oauth_pools", ()) or ()
    if any(
        getattr(pool, "enabled_count", 0) >= 2
        or len({pid for _, pid in getattr(pool, "seat_bindings", ()) if pid}) >= 2
        for pool in oauth_pools
    ):
        return True
    distinct_profiles = {
        m.account_profile
        for m in getattr(team_snapshot, "members", ())
        if getattr(m, "account_profile", None)
    }
    return len(distinct_profiles) >= 2


def collect_session_account_peer_labels(app: Any) -> tuple[str, ...]:
    """Collect all distinct account labels across enabled OAuth pools, pins, and team members."""
    labels: list[str] = []
    seen: set[str] = set()
    team_snapshot = _snapshot_field(app, "team_snapshot")
    if team_snapshot is None:
        return ()
    for pool in getattr(team_snapshot, "oauth_pools", ()) or ():
        id_to_lbl: dict[str, str] = {}
        for pid, lbl in getattr(pool, "enabled_profiles", ()):
            clean = str(lbl or "").strip()
            if pid and clean:
                id_to_lbl[str(pid).strip()] = clean
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                labels.append(clean)
        for _, assigned_pid in getattr(pool, "assignments", ()):
            cand = id_to_lbl.get(str(assigned_pid or "").strip()) or str(assigned_pid or "").strip()
            if cand and cand.lower() not in seen:
                seen.add(cand.lower())
                labels.append(cand)
    for member in getattr(team_snapshot, "members", ()):
        clean = str(getattr(member, "account_label", "") or "").strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            labels.append(clean)
    return tuple(labels)


def resolve_member_account_label(
    app: Any,
    workgroup_name: str | None,
    agent_name: str | None,
) -> str:
    """Resolve `(workgroup_name, agent_name)`'s bound account label across rotations and sidecars."""
    raw_ag = (agent_name or "").strip()
    if not raw_ag:
        return ""
    wg_from_ag, bare_ag = split_member_reference(raw_ag)
    raw_wg = (workgroup_name or "").strip()
    _, tail_wg = split_member_reference(raw_wg)
    effective_wg = tail_wg or raw_wg or wg_from_ag
    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        effective_wg,
        bare_ag or raw_ag,
    )

    team_snapshot = _snapshot_field(app, "team_snapshot")
    if team_snapshot is None:
        return ""
    base_match = ""
    for member in getattr(team_snapshot, "members", ()):
        m_label = str(getattr(member, "account_label", "") or "").strip()
        if not m_label:
            continue
        m_wg = str(getattr(member, "workgroup", "") or "").strip()
        m_ag = str(getattr(member, "agent", "") or "").strip()
        if m_ag == (bare_ag or raw_ag) and (not clean_group or m_wg.lower() == clean_group):
            return m_label
        _, _, m_base_ag, m_base_full = normalize_member_base_seat(m_wg, m_ag)
        if (m_base_full == base_full_seat or (not clean_group and m_base_ag == base_agent)) and (
            not base_match or getattr(member, "state", "") != "retired"
        ):
            base_match = m_label
    if base_match:
        return base_match

    for pool in getattr(team_snapshot, "oauth_pools", ()) or ():
        label_by_id = dict(getattr(pool, "enabled_profiles", ()))
        seat_bindings = dict(getattr(pool, "seat_bindings", ()))
        for cand_key in (
            f"{clean_group}/{clean_agent}" if clean_group else clean_agent,
            base_full_seat,
            clean_agent,
            base_agent,
        ):
            if cand_key and (pid := seat_bindings.get(cand_key)):
                return label_by_id.get(pid, pid)
        assignments = dict(getattr(pool, "assignments", ()))
        if assigned_tok := match_seat_assignment(
            assignments,
            clean_group=clean_group,
            clean_agent=clean_agent,
            base_agent=base_agent,
            base_full_seat=base_full_seat,
        ):
            return label_by_id.get(assigned_tok, assigned_tok)
    return ""


def resolve_node_role_account(
    app: Any,
    item: ExplorationItem | None,
    role: Literal["explorer", "checker", "experimenter"],
) -> str:
    """Resolve the account label bound to `item`'s `explorer`, `checker`, or `experimenter`."""
    if item is None or (role == "explorer" and item.reused_from):
        return ""
    raw_agent = {
        "explorer": item.explorer_name,
        "checker": item.checker_name,
        "experimenter": item.experimenter_name,
    }[role]
    if not raw_agent:
        return ""
    default_wg = {
        "explorer": item.workgroup_name or "explorers",
        "checker": "checkers",
        "experimenter": "experimenters",
    }[role]
    return resolve_member_account_label(app, default_wg, raw_agent)


def provisional_step_label(
    step: str,
    language: UiLanguage,
    *,
    mini: bool = False,
) -> str:
    """Return a concise localized stage label for a pre-node provisional direction/study card."""
    cleaned = step.strip().lower()
    if mini:
        if language == "zh":
            mini_zh = {
                "select_direction": "选方向",
                "study_primary": "调研学习",
                "study_framework": "调研学习",
                "study_environment": "调研学习",
                "survey_and_screen": "调研学习",
                "prepare_baseline": "准备基线",
                "bootstrap_baseline": "准备基线",
                "adopt_reference": "评估引用",
                "check_reference_adoption": "评估引用",
                "scope_and_design": "摸底设计",
                "implement_slice_and_verify": "代码实现",
                "implement_and_probe": "代码实现",
                "settle_turn": "结项收口",
                "diagnose_inner": "诊断内层",
                "evolve_or_observe": "演进流程",
            }
            if label := mini_zh.get(cleaned):
                return label
        else:
            mini_en = {
                "select_direction": "Selecting",
                "study_primary": "Studying",
                "study_framework": "Studying",
                "study_environment": "Studying",
                "survey_and_screen": "Studying",
                "prepare_baseline": "Baseline",
                "bootstrap_baseline": "Baseline",
                "adopt_reference": "References",
                "check_reference_adoption": "References",
                "scope_and_design": "Scoping",
                "implement_slice_and_verify": "Implementing",
                "implement_and_probe": "Implementing",
                "settle_turn": "Settling",
                "diagnose_inner": "Diagnosing",
                "evolve_or_observe": "Evolving",
            }
            if label := mini_en.get(cleaned):
                return label
    key_map = {
        "select_direction": "Selecting direction",
        "study_primary": "Studying sources",
        "study_framework": "Studying sources",
        "study_environment": "Studying sources",
        "survey_and_screen": "Studying sources",
        "prepare_baseline": "Preparing baseline",
        "bootstrap_baseline": "Preparing baseline",
        "adopt_reference": "Checking references",
        "check_reference_adoption": "Checking references",
        "scope_and_design": "Scoping design",
        "implement_slice_and_verify": "Implementing",
        "implement_and_probe": "Implementing",
        "settle_turn": "Settling turn",
        "diagnose_inner": "Diagnosing run",
        "evolve_or_observe": "Evolving workflow",
    }
    if canonical := key_map.get(cleaned):
        return translate(canonical, language)
    words = [w for w in cleaned.replace("-", "_").split("_") if w]
    if not words:
        return translate("Selecting direction", language)
    return " ".join(words).capitalize()


def resolve_node_role_model(
    app: Any,
    item: ExplorationItem | None,
    role: Literal["explorer", "checker", "experimenter"],
) -> str:
    """Resolve the model used by `item`'s `explorer`, `checker`, or `experimenter`."""
    if item is None:
        return ""
    direct = {
        "explorer": item.explorer_model,
        "checker": item.checker_model,
        "experimenter": item.experimenter_model,
    }[role]
    if direct:
        return clean_model_label(direct)

    if role == "explorer" and item.reused_from:
        reference_models: Mapping[str, str] | None = _snapshot_field(app, "reference_models")
        return clean_model_label(
            reference_models.get(item.reused_from) if reference_models is not None else None
        )

    raw_agent_name = {
        "explorer": item.explorer_name,
        "checker": item.checker_name,
        "experimenter": item.experimenter_name,
    }[role]
    if not raw_agent_name:
        return ""
    wg_hint, bare_agent = split_member_reference(raw_agent_name)
    agent_candidates = {bare_agent, raw_agent_name.strip()} - {""}
    expected_workgroup = (
        wg_hint
        or {
            "explorer": item.workgroup_name or "explorers",
            "checker": "checkers",
            "experimenter": "experimenters",
        }[role]
    )

    team_snapshot = _snapshot_field(app, "team_snapshot")
    if team_snapshot is not None:
        fallback_model = ""
        for member in team_snapshot.members:
            prior_set = getattr(member, "prior_agents", ())
            if (
                member.agent in agent_candidates or any(p in agent_candidates for p in prior_set)
            ) and member.model:
                if not expected_workgroup or member.workgroup == expected_workgroup:
                    return clean_model_label(member.model)
                if not fallback_model:
                    fallback_model = clean_model_label(member.model)
        if fallback_model:
            return fallback_model

    usage_summary = _snapshot_field(app, "usage_summary")
    if usage_summary is not None:
        fallback_usage_model = ""
        for member in usage_summary.members:
            if member.agent not in agent_candidates:
                continue
            candidate_model = ""
            if member.by_model:
                best = max(member.by_model.items(), key=lambda kv: kv[1].total_tokens)[0]
                candidate_model = clean_model_label(best)
            elif member.models:
                candidate_model = clean_model_label(member.models[0])
            if not candidate_model:
                continue
            if not expected_workgroup or member.workgroup == expected_workgroup:
                return candidate_model
            if not fallback_usage_model:
                fallback_usage_model = candidate_model
        if fallback_usage_model:
            return fallback_usage_model
    return ""


def resolve_node_agent_role(
    app: Any,
    agent_name: str | None,
    workgroup_name: str | None,
    fallback_role: str,
) -> str:
    """Resolve `agent_name`'s declared role dynamically across any built-in or custom workflow."""
    if not agent_name:
        return fallback_role
    wg_hint, bare_agent = split_member_reference(agent_name)
    agent_candidates = {bare_agent, agent_name.strip()} - {""}
    effective_wg = workgroup_name or wg_hint or None
    team_snapshot = _snapshot_field(app, "team_snapshot")
    if team_snapshot is not None:
        fallback_match = ""
        for member in team_snapshot.members:
            prior_set = getattr(member, "prior_agents", ())
            if (
                member.agent in agent_candidates or any(p in agent_candidates for p in prior_set)
            ) and member.role:
                role_val = infer_role_name(member.role, {}) if "/" in member.role else member.role
                if not effective_wg or member.workgroup == effective_wg:
                    return role_val
                if not fallback_match:
                    fallback_match = role_val
        if fallback_match:
            return fallback_match
    usage_summary = _snapshot_field(app, "usage_summary")
    if usage_summary is not None:
        for member in usage_summary.members:
            if member.agent in agent_candidates and member.role:
                return infer_role_name(member.role, {}) if "/" in member.role else member.role
    return infer_role_name(agent_name, {}) or fallback_role


ZH_TRANSLATIONS: dict[str, str] = {
    "0-token eval": "自动评测",
    AUTO_EVAL_AGENT_NAME: "自动评测",
    "No explorations to display": "暂无可显示的探索节点",
    "No team members to display": "暂无可显示的团队成员",
    "No measured metrics to plot yet": "暂无可绘制的实验指标",
    "Zoom out (-)": "缩小进展图 (-)",
    "Reset zoom (0)": "重置进展图缩放 (0)",
    "Zoom in (+)": "放大进展图 (+)",
    "Waiting for task submission…": "等待提交任务…",
    "New explorations are paused.": "新探索已暂停。",
    "Exploration is paused.": "探索已暂停。",
    "Waiting for baseline #0 to be registered…": "等待登记基线 #0…",
    "Overview": "概览",
    "Goal": "优化目标",
    "Open →": "进入 →",
    "{total} nodes ({mature} mature)": "{total} 节点（{mature} 已成熟）",
    "{total} nodes": "{total} 节点",
    "Expand": "展开",
    "Experiment host & resources": "实验主机与资源",
    "Host & resources": "主机与资源",
    "SSH ({host})": "远端 {host}",
    "Local": "本机",
    "Compute slots": "实验槽位",
    "{busy}/{online} in use": "{busy}/{online} 使用中",
    "{online} ready": "{online} 就绪",
    "RAM {avail:.0f} / {total:.0f} GiB avail": "内存可用 {avail:.0f} / {total:.0f} GiB",
    "GPU {gpu}": "GPU {gpu}",
    "Explorations": "探索进展",
    "Unadopted": "未采纳",
    "Benchmark comparison": "实验对比",
    "Subworkflows": "子工作流",
    "{count} runs": "共 {count} 个",
    "{count} articles": "{count} 篇知识",
    "Details →": "详情 →",
    "{count} nodes": "共 {count} 个",
    "Node": "节点",
    "Adopted {conditions}": "已采纳：{conditions}",
    "control #{source}": "对照 #{source}",
    "Experiment cleanup unconfirmed": "待确认资源清理",
    "Verify jobs stopped before reusing resources: {nodes}": (
        "复用设备前请核实作业已停止并释放资源：{nodes}"
    ),
    "Cost & usage": "成本与用量",
    "Message space": "消息空间",
    "Global shared": "全局共享",
    "Global messages": "全局消息",
    "Workgroup {name}": "同组可见：{name}",
    "Direct messages": "定向消息",
    "Shared benchmarks": "基准与验证",
    "Shared profiles": "性能画像",
    "Shared tools": "共享工具",
    "Shared simulators": "模拟与重放",
    "Shared scripts": "运行脚本",
    "Shared fixtures": "测试样本",
    "Shared module {name}": "共享模块：{name}",
    "Team broadcast": "全局广播",
    "Group channel": "组内频道",
    "{count} msgs": "{count} 条消息",
    "latest {time}": "最新 {time}",
    "No messages in message space yet": "消息空间暂无内容",
    "Knowledge": "知识",
    "Knowledge Index": "知识索引",
    "Knowledge pool": "知识池",
    "Session knowledge": "本场知识",
    "Mounted knowledge": "挂载知识包",
    "Session entry": "本场新增",
    "{count} files ({local_count} local)": "{count} 个配套文件（含 {local_count} 本地私有）",
    "{count} files": "{count} 个配套文件",
    "1 file": "1 个配套文件",
    "Companion files ({count})": "配套文件（{count}）",
    "public": "公开",
    "local": "本地私有",
    "session": "本场",
    "{count} lines ({size})": "{count} 行 ({size})",
    "1 line ({size})": "1 行 ({size})",
    "binary ({size})": "二进制 ({size})",
    "Collapse file": "收起此文件",
    "Collapse entry": "收起此卡片",
    "No knowledge entries yet": "暂无知识条目",
    "No token or experiment usage recorded yet": "暂无模型 Token 或实验算力记录",
    "Estimated cost": "估算成本",
    "Unpriced": "未定价",
    "Total tokens": "总 Token",
    "Cache hit": "缓存命中率",
    "cache": "缓存",
    "Active runtime": "活跃运行时长",
    "Experiment compute": "实验算力耗时",
    "{wall} ({units} unit-time)": "{wall}（设备单元时长 {units}）",
    "Unpriced models": "未定价模型",
    "{models} (set rates in ~/.config/forersi/pricing.toml)": (
        "{models}（可在 ~/.config/forersi/pricing.toml 配置单价）"
    ),
    "By role": "按角色查看",
    "By model": "按模型查看",
    "By node": "按节点查看",
    "($/1M: in/cache/out, ↑ tiered)": "（单价 $/1M：输入/缓存/输出，↑ 含长上下文阶梯）",
    "Role": "角色",
    "Model": "模型",
    "Session overhead": "会话公共开销",
    "Cost": "成本",
    "Rate ($/1M)": "单价 ($/1M)",
    "Share": "占比",
    "Calls": "调用",
    "Input (cached)": "输入（缓存率）",
    "{turns} calls": "{turns} 次调用",
    "Output": "输出",
    "Total": "总计",
    "Est. cost": "估算成本",
    "Members": "按成员查看",
    "Member": "成员",
    "Account": "账号",
    "Harness": "运行后端",
    "{count} accounts": "{count} 个账号并发",
    "Pool relay active": "局部限流已接力",
    "{tokens} tok": "{tokens} Token",
    "Click for cost & usage details": "点击查看成本与用量明细",
    "Proposal": "节点方案",
    "Proposal summary": "方案说明",
    "Expected targets": "预期目标",
    "Experiments": "实验数据",
    "Watchdog report": "巡查报告",
    "Review report": "盲审报告",
    "Watchdog #{number}": "巡查报告 #{number}",
    "Review #{number}": "第 {number} 次巡查",
    "Cannot read file": "无法读取文件",
    "Loading report…": "正在读取报告…",
    "Loading file…": "正在读取文件…",
    "Empty file": "空文件",
    "Parents": "父节点",
    "base #{parent_id}": "起点 #{parent_id}",
    "fallback base #{parent_id}": "回退起点 #{parent_id}",
    "running": "运行中",
    "Outcome": "实验结论",
    "Experiment details": "实验记录",
    "Experiment running…": "评测运行中…",
    "Duration": "耗时",
    "Explore": "探索",
    "Queue": "排队",
    "Experiment": "实验",
    "Review": "审查",
    "Reviewing": "审查中",
    "Running (est. {duration})": "实验中（预计 {duration}）",
    "Adopted conditions": "采纳工况",
    "Reusable contributions": "可复用产出",
    "Mechanism family": "机制类别",
    "External references": "外部引用",
    "Knowledge references": "知识引用",
    "Fast probe (<15s)": "快速探针 (<15s)",
    "Exploration graph": "探索图",
    "Knowledge graph": "知识图谱",
    "Review verdicts": "审查裁决",
    "Oversight timeline": "巡检脉络",
    "Oversight steps": "巡检步骤",
    "Waiting for candidate reviews…": "等待候选节点进入盲审…",
    "Waiting for Watchdog check-in…": "等待首次巡检报告发布…",
    "Shift {gen}": "第{gen}棒",
    "{count} reports": "{count} 份报告",
    "{count} checks": "{count} 次",
    "{count} cards": "{count} 篇卡",
    "{count} reviewed": "已审 {count}",
    "1 eval": "已测 1",
    "{count} evals": "已测 {count}",
    "{count} delivered": "已交付 {count}",
    "{count} done": "交付 {count}",
    "Verifying knowledge cards…": "校验九小节知识卡片…",
    "Inspecting target session…": "巡检目标会话中…",
    "Upstream input": "上游输入源",
    "Verification & cards": "盲审与成卡",
    "Pending review queue": "上游待审队列",
    "Monitored target session": "被监督目标会话",
    "Parent session": "父级目标会话",
    "Empirical stream": "实证输入流",
    "Reference sessions": "历史参考会话",
    "Reference archive": "历史归档源",
    "Completed session distillation": "历史会话跨分支提纯",
    "Survey sources": "多源调研输入",
    "Multi-source literature & code survey": "多源一手文献与源码拓荒",
    "Candidate queue": "候选待审队列",
    "Node verification": "节点盲审",
    "Frontier & seats": "席位与前沿脉搏",
    "Eval pipeline": "评测与租约流水",
    "Reflection cadence": "战略反思节律",
    "Empirical": "本场实证",
    "Distilled": "历史提纯",
    "Survey prior": "调研先验",
    "+{count} scripts": "+{count} 脚本",
    "Turn {turn} verified": "已核验（第 {turn} 轮）",
    "Verified T{turn}": "第 {turn} 轮已核验",
    "Checker verified": "盲审已核验",
    "{count} linked": "关联 {count} 篇",
    "Adopted": "已通过",
    "Stepping stone": "垫脚石",
    "Not passed": "未通过",
    "Knowledge verified": "知识已核验",
    "Pool repair": "池校准回退",
    "Seat respawn": "重启换班",
    "Preempt steer": "即时纠偏",
    "Step steer": "步界指引",
    "Healthy pulse": "巡检正常",
    "Oversight pulse": "常规巡检",
    "Strategic reflection": "战略反思",
    "★ Reflection #{cycle}": "★ 战略反思 #{cycle}",
    "nodes": "节点",
    "Graph": "图谱",
    "Charts": "曲线",
    "Shared": "消息",
    "KB": "知识",
    "Plan": "方案",
    "Results": "实验",
    "Report": "报告",
    "Agent team": "团队",
    "Progress charts": "进展曲线",
    "Milestones": "里程碑演进",
    "Milestones:": "里程碑",
    "Trajectory": "轨迹",
    "Search trajectory": "探索轨迹",
    "X-axis": "横轴",
    "Y-axis": "纵轴",
    "Raw": "原始值",
    "Gain %": "提升 %",
    "Multiple ×": "倍数 ×",
    "Time": "时间",
    "Step": "步次",
    "Tokens": "Token",
    "Compute": "算力",
    "PNG ↗": "高清图 ↗",
    "Milestones chart": "里程碑图",
    "Trajectory chart": "轨迹图",
    "Rendering chart PNG…": "正在生成高清图表…",
    "{valid} valid": "{valid} 有效",
    "{screen} screen": "{screen} 快筛",
    "{failed} failed": "{failed} 失败",
    "Control": "全局",
    "Control & oversight": "全局与巡检",
    "Oversight pool": "巡检池",
    "Review pool": "审查池",
    "Experiment pool": "实验池",
    "Exploration pool": "探索池",
    "To conclude": "已测待结项",
    "Queued for experiment": "排队等实验",
    "Queued for review": "待盲审",
    "Awaiting conclusion": "已测待结项",
    "Awaiting closeout": "待结项确认",
    "Awaiting instruction": "待新指令",
    "Awaiting quota": "待配额",
    "Awaiting slot": "等调度槽位",
    "{item} queued for experiment": "等 {item} 评测",
    "{item} queued for review": "等 {item} 盲审",
    "{item} awaiting conclusion": "{item} 已测待结项",
    "{item} awaiting instruction": "{item} 待新指令",
    "{item} awaiting slot": "{item} 等调度槽位",
    "Awaiting experiment queue": "等评测队列",
    "Awaiting review queue": "等盲审",
    "Awaiting curation batch": "等知识整理",
    "Oversight standby": "巡检静默待命",
    "Pending explorers (×{count})": "待启动探索者（×{count}）",
    "Starts once baseline #0 is registered": "基线 #0 登记通过后启动",
    "Parsing task…": "解析任务需求…",
    "Handling escalation…": "处理巡查上报…",
    "Confirming resume plan…": "确认恢复方案…",
    "Preparing cluster & runbook…": "准备集群环境与实验手册…",
    "Auditing codebase & eval rules…": "摸底代码架构与评测基准…",
    "Studying framework…": "熟悉代码库与评估规范…",
    "Preparing #0 baseline…": "准备 #0 基线…",
    "Selecting direction…": "拟定新探索方向…",
    "Implementing {item}…": "代码实现 {item}…",
    "Implementing…": "代码实现中…",
    "Running {item}…": "运行 {item} 实验…",
    "Running experiment…": "实验运行中…",
    "Checking running experiments…": "巡检后台实验中…",
    "Concluding {item}…": "分析 {item} 实验结果…",
    "Analyzing results…": "分析实验结果…",
    "Auditing {item} publication…": "终审 {item} 发布…",
    "Auditing publication batch…": "批量终审候选发布…",
    "Auditing workflow…": "终审候选工作流…",
    "Cross-branch review…": "跨分支巡检与总结…",
    "Curating knowledge…": "整理本场知识…",
    "Reviewing knowledge cards…": "盲审知识卡片…",
    "Distilling reference knowledge…": "提炼历史会话知识…",
    "Surveying primary sources…": "深调多源文献与源码…",
    "Authoring knowledge cards…": "撰写与修订知识卡片…",
    "Scoping design…": "摸底架构与设计方案…",
    "Diagnosing inner run…": "诊断内层会话…",
    "Evolving workflow…": "演进候选工作流…",
    "Supervising {item}…": "监督 {item}…",
    "Supervising inner run…": "监督内层运行…",
    "Running…": "运行中…",
    "sub {active}/{limit}": "子代理 {active}/{limit}",
    "sub {active}": "子代理 {active}",
    "Queued {item}": "{item} 排队中",
    "Awaiting {item} eval": "等 {item} 评测",
    "Awaiting {item} review": "等 {item} 盲审",
    "Waiting on {item} experiment": "等 {item} 评测",
    "Waiting on {item} review": "等 {item} 盲审",
    "Waiting on {item} closeout": "等 {item} 结项",
    "Monitoring {item}": "监控 {item} 实验",
    "Monitoring {item} inner run": "观察 {item} 内层运行",
    "Monitoring inner run": "观察内层运行",
    "Ready": "已就绪",
    "Queued": "排队中",
    "Sign in required": "需登录",
    "Sign in required ({harnesses})": "需登录（{harnesses}）",
    "Idle": "休眠中",
    "Shift ended": "已换班",
    "Retired": "已换班",
    "retired": "已换班",
    "Finished": "已结束",
    "{count} reviews": "已发 {count} 份报告",
    "Team": "负责组",
    "Coordinator": "协调",
    "Explorer": "探索",
    "Supervisor": "监督",
    "Maintainer": "维护",
    "Auditor": "稽核",
    "Verifier": "核验",
    "Designer": "设计",
    "Watchdog": "巡检",
    "Checker": "审查",
    "Experimenter": "实验",
    "Design & iteration log": "方案与推进记录",
    "Conclusion": "方案结论",
    "Experiment request": "实验需求",
    "Commands": "执行命令",
    "Parent controls": "父节点实验对照",
    "Measurements": "测量指标",
    "Default config OOM (see child control)": "默认参数显存不足（由子分支补测基线）",
    "Baseline failed ({count})": "默认配置评测失败（{count}项）",
    "Evaluation failed ({count})": "评测失败（{count}项）",
    "Revising for retry": "修复重试实现中",
    "Screen": "快筛",
    "Published": "已发布",
    "Metric": "指标",
    "Measured value": "实验值",
    "Value": "实验值",
    "Baseline": "基线",
    "vs #{id}": "相比 #{id}",
    "vs strongest #{id}": "相比最强 #{id}",
    "Expected value": "预期值",
    "Expected": "预期值",
    "Control baseline": "对照基线",
    "Failed": "已失败",
    "Improved": "有效提升",
    "Screen reference": "快筛参考",
    "Regressed": "回退",
    "Regressed / failed": "回退/失败",
    "Branch stop reason": "分支停止原因",
    "Pausing": "暂停中",
    "Paused": "已暂停",
    "Running": "运行中",
    "Completed": "已完成",
    "Interrupted": "已中断",
    "new": "本轮",
    "Release divider to fit chart": "松开分隔条后自动适配图表",
    "Expand upper pane to view chart": "拉高上方区域以查看图表",
    "Doc": "文档",
    "Config": "配置",
    "Data": "数据",
    "Registered starting workflow baseline #0.": "已登记初始工作流基线 #0。",
    "Stopped": "已停止",
    "{phase} ({state})": "{phase}（{state}）",
    "Experiment team blocked": "实验团队受阻",
    "Resource allocation failed. Ask the Coordinator to resubmit the task to retry.": (
        "资源分配失败。请让协调者重新提交任务以重试。"
    ),
    "Experiment cleanup is unconfirmed.": "实验资源清理尚未确认。",
    "Verify cleanup and notify the Coordinator.": "请核实清理后通知协调者。",
    "Check that jobs stopped and resources were released.": "请核实作业是否结束、资源是否释放。",
    "No experiment result yet": "暂无实验数据",
    "External reference": "外部引用",
    "Reused": "复用",
    "Reused {source}": "复用 {source}",
    "Resuming workflow…": "正在恢复工作流…",
    "Terminating task…": "正在终止任务…",
    "Reviewing reference adoption…": "审核历史引用迁移…",
    "Approved": "已批准",
    "Rejected": "已拒绝",
    "Exploring": "探索中",
    "Experimenting": "实验中",
    "Blocked": "受阻",
    "Not adopted": "未采纳",
    "Mature": "已成熟",
    "ref": "快筛",
    "Accounts & budgets": "账号与预算",
    "Models & budgets": "账号与预算",
    "By harness & budget": "按后端统计",
    "Cap": "分项上限",
    "Unlimited": "不限",
    "Healthy": "正常",
    "Quota out": "额度用尽",
    "Cap reached": "已达上限",
    "Partial quota": "部分模型限流",
    "Failover active": "已自动接力",
    "Remote host ({host})": "远端主机（{host}）",
    "Experiment compute resources": "实验计算资源",
    "Local machine": "本机环境",
    "{cores} CPU cores": "{cores} 核 CPU",
    "{cores} CPU cores (load {load:.1f})": "{cores} 核 CPU（负载 {load:.1f}）",
    "{ram:.0f} GiB RAM": "{ram:.0f} GiB 内存",
    "load {load:.1f}": "负载 {load:.1f}",
    "Disk {free:.1f} / {total:.1f} GiB free ({used:.0f}% used)": (
        "磁盘可用 {free:.1f} / {total:.1f} GiB（已用 {used:.0f}%）"
    ),
    "Target environment": "目标环境",
    "Resource slot": "资源槽位",
    "Status": "状态",
    "Active lease": "当前占用",
    "Specification": "规格说明",
    "In use": "使用中",
    "Standby": "待申请",
    "Live experiments": "实验实时进展",
    "{mature} mature / {total} nodes": "{mature} 已成熟 / 共 {total} 节点",
    "Active workflow #{cid}": "当前工作流 #{cid}",
    "{count} mature": "{count} 已成熟",
    "{count} running": "{count} 实验中",
    "{count} awaiting review": "{count} 待复核",
    "{count} queued": "{count} 排队",
    "Open experiments →": "进入实验详情 →",
    "Condition / Metric": "条件 / 指标",
    "#0 Baseline": "#0 基线",
    "Best valid": "当前最优",
    "Change": "提升",
    "awaiting review": "待复核",
    "Slots {busy}/{online} ({total})": "槽位 {busy}/{online}（共 {total}）",
    "Slots {busy}/{online}": "槽位 {busy}/{online}",
    "Inner experiments ({name})": "内层实验 ({name})",
    "Compacted {count}x (press R to refresh)": "已压缩 {count} 次（按 R 刷新）",
    "Context ceiling reached (press R to refresh)": "上下文已达上限（按 R 刷新）",
    "Refresh {agent} conversation (1 compaction)?": "原位刷新 {agent} 对话会话（已压缩 1 次）？",
    "Refresh {agent} conversation ({count} compactions)?": "原位刷新 {agent} 对话会话（已压缩 {count} 次）？",
    "Refresh {agent} conversation (context ceiling reached)?": "原位刷新 {agent} 对话会话（上下文已达上限）？",
    "Replaces the degraded context window in place while deterministically carrying over all verbatim user prompts, recent visible replies, and live session ledgers.": (
        "原位替换多次压缩老化的对话窗口，自动零改写带入本场全部用户原话、近期完整可见问答与实时工作记录。"
    ),
    "Refresh now (R)": "立即刷新 (R)",
    "Cancel (Esc)": "取消 (Esc)",
    "Refreshing {agent} conversation in place…": "正在原位刷新 {agent} 对话窗口…",
    "Details": "详情",
    "Details (d)": "详情 (d)",
    "Pause & fault diagnostics": "异常与暂停诊断",
    "Collapse": "收起",
    "Copy details": "复制详情",
    "Copy (c)": "复制 (c)",
    "Close (Esc)": "关闭 (Esc)",
    "Open {member} →": "定位 {member} →",
    "Open inner session →": "进入子会话 →",
    "Inner session": "关联子会话",
    "Associated member": "关联成员",
    "Workflow log": "运行日志",
    "Recent workflow.log error excerpt": "workflow.log 尾部异常摘录",
    "New node": "新节点",
    "Selecting direction": "选方向中",
    "Studying sources": "调研学习中",
    "Preparing baseline": "准备基线中",
    "Checking references": "评估历史引用中",
    "Scoping design": "摸底设计中",
    "Implementing": "代码实现中",
    "Settling turn": "结项收口中",
    "Diagnosing run": "诊断内层会话中",
    "Evolving workflow": "演进工作流中",
    "Current stage": "当前阶段",
    "Elapsed": "已运行",
    "Stage status": "阶段说明",
    "Seat focus": "席位分工",
    "Open {member} terminal →": "进入 {member} 终端 →",
    "Copied full diagnostic details": "已复制完整诊断信息",
    "Remote SSH mirror skipped oversized file(s): {files}": "远端文件超出同步上限已跳过：{files}",
}


def display_harness_badge(harness_name: str) -> str:
    """Format canonical harness names into concise operator labels (`antigravity` -> `agy`)."""
    cleaned = harness_name.strip().lower()
    if cleaned in ("antigravity", "agy"):
        return "agy"
    if cleaned in ("claude_code", "claude"):
        return "claude"
    return cleaned or "default"


def summarize_pause_reason(
    *,
    state_value: str | None,
    stop_reason: str | None,
    task_stop_cause: str | None,
    task_stop_reason: str | None,
    language: UiLanguage,
    paused_at_epoch: float | None = None,
    now_epoch: float | None = None,
    auto_resume_enabled: bool = False,
    quota_inspection: tuple[float | None, bool] | None = None,
    task_stop_evidence: str | None = None,
    ssh_disconnect_error: str | None = None,
    spend_checkpoint_pause: tuple[float, float] | None = None,
) -> PauseDiagnostic | None:
    """Classify and localize why a session is currently paused, stopped, or failed."""
    is_zh = language == "zh"
    if ssh_disconnect_error and (stripped_ssh := ssh_disconnect_error.strip()):
        ssh_target, remote_name, ssh_err = "", "", stripped_ssh
        if stripped_ssh.startswith("{"):
            with suppress(json.JSONDecodeError, TypeError, ValueError):
                if isinstance(parsed := json.loads(stripped_ssh), dict):
                    ssh_target = str(parsed.get("ssh_target") or "").strip()
                    remote_name = str(parsed.get("remote_session") or "").strip()
                    ssh_err = str(parsed.get("error") or "").strip() or stripped_ssh
        badge = f" ({ssh_target})" if ssh_target else ""
        title = f"SSH 远端连接已断开{badge}" if is_zh else f"SSH stream disconnected{badge}"
        clean_err = " ".join(ssh_err.split())
        short_err = clean_err if len(clean_err) <= 44 else f"{clean_err[:41]}..."
        short = f"{title}{'：' if is_zh else ': '}{short_err}" if short_err else title
        detail = (
            f"{clean_err}（后台正在自动尝试重连）。"
            if is_zh
            else f"{clean_err} (reconnecting in background)."
        )
        note = (
            "本机查看器正在后台退避重连，远端会话与实验不会因本机断流而终止。"
            if is_zh
            else "The local viewer is retrying the SSH stream in the background; remote execution continues undisturbed."
        )
        cmd = (
            f"\n{'手动重连命令：' if is_zh else 'Manual reconnect command: '}forersi --ssh {ssh_target} --session {remote_name}"
            if (ssh_target and remote_name)
            else ""
        )
        return PauseDiagnostic(
            "fault",
            "interrupted",
            short,
            title,
            detail,
            detail,
            full_detail=f"{ssh_err}\n\n{note}{cmd}".strip(),
            has_more_detail=True,
        )

    if state_value in (None, "running", "unknown"):
        return None

    primary_raw = task_stop_reason or stop_reason or ""
    raw_blocks: list[str] = []
    for candidate in (primary_raw, stop_reason if task_stop_reason else None, task_stop_evidence):
        if (
            candidate
            and (cleaned := _clean_multiline_diagnostics(candidate))
            and not any(cleaned in b for b in raw_blocks)
        ):
            raw_blocks.append(cleaned)
    raw_multiline = "\n\n".join(raw_blocks)
    raw = " ".join(primary_raw.split()).strip()
    lower = raw.lower()
    fault_branches = [
        " ".join(branch.split()).lower()
        for branch in _FAULT_BRANCH_SPLIT_RE.split(primary_raw.strip())
        if branch.strip()
    ] or ([lower] if lower else [])
    clean_raw = strip_raw_json_diagnostics(raw)
    detected_actor = extract_pause_actor_member(raw_multiline or raw)

    def _diag(
        kind: PauseKind,
        sidebar_token: str,
        short_masthead: str,
        title: str,
        detail: str,
        toast: str | None = None,
        *,
        exhausted_model: str | None = None,
        reset_eta: str | None = None,
        quota_reset_due: bool = False,
        auto_resume_ready: bool = False,
        actor_override: str | None = None,
        trivial: bool = False,
    ) -> PauseDiagnostic:
        resolved_toast = detail if toast is None else toast
        has_extra = bool(
            raw_multiline and not trivial and raw_multiline not in (detail, short_masthead)
        )
        if kind == "fault":
            full_body = (
                f"{raw_multiline}\n\n{detail}"
                if (raw_multiline and raw_multiline not in detail)
                else (raw_multiline or detail)
            )
        elif has_extra:
            full_body = (
                f"{detail}\n\n{'原始说明：' if is_zh else 'Raw diagnostic:'}\n{raw_multiline}"
            )
        else:
            full_body = detail
        has_more = not trivial and bool(
            kind == "fault"
            or "\n" in full_body
            or len(clean_raw) > 52
            or "..." in short_masthead
            or (task_stop_evidence and task_stop_evidence.strip())
        )
        return PauseDiagnostic(
            kind,
            sidebar_token,
            short_masthead,
            title,
            detail,
            resolved_toast,
            exhausted_model=exhausted_model,
            reset_eta=reset_eta,
            quota_reset_due=quota_reset_due,
            auto_resume_ready=auto_resume_ready,
            full_detail=full_body.strip(),
            actor_member=actor_override or detected_actor,
            has_more_detail=has_more,
        )

    if task_stop_cause == "deadline":
        title = "运行时间已达上限" if is_zh else "Time budget reached"
        detail = (
            "已达到设定的运行时间上限。"
            if is_zh
            else (clean_raw or "Configured time limit reached.")
        )
        return _diag("deadline", "stopped_deadline", title, title, detail)

    if task_stop_cause == "budget":
        title = "预算已达上限" if is_zh else "Cost / token budget reached"
        short = "预算已达上限" if is_zh else "Budget limit reached"
        detail = (
            "已达到设定的费用或 Token 上限。"
            if is_zh
            else (clean_raw or "Configured cost or token budget reached.")
        )
        return _diag("budget", "stopped_budget", short, title, detail)

    if task_stop_cause == "condition":
        title = "已达标停止" if is_zh else "Stop condition met"
        return _diag("condition", "stopped_condition", title, title, clean_raw or title)

    if state_value == "completed":
        title = "任务已完成" if is_zh else "Session completed"
        msg = (
            "工作流已正常结项。"
            if (is_zh and not contains_cjk(clean_raw))
            else (clean_raw or title)
        )
        return _diag(
            "completed",
            "completed",
            title,
            title,
            msg,
            trivial=not raw_multiline or ("\n" not in raw_multiline and len(clean_raw) <= 52),
        )

    if spend_checkpoint_pause is not None:
        spent_lbl = format_usd(spend_checkpoint_pause[0])
        target_lbl = format_usd(spend_checkpoint_pause[1])
        title = "已达阶段花费暂停点" if is_zh else "Spend checkpoint pause reached"
        short = (
            f"已达阶段花费暂停点（{target_lbl}）"
            if is_zh
            else f"Paused at spend checkpoint ({target_lbl})"
        )
        detail = (
            f"累计花费已达本次设定的暂停水位 {target_lbl}（当前 {spent_lbl}），"
            "全部现场与检查点已完整保留，复盘后可直接恢复运行。"
            if is_zh
            else (
                f"Cumulative spend reached the one-shot pause watermark ({spent_lbl} / {target_lbl}). "
                "All in-flight state and checkpoints are preserved; resume anytime after review."
            )
        )
        return _diag("spend_pause", "paused", short, title, detail)

    is_standard_operator_msg = is_controlled_operator_stop_reason(raw)
    if task_stop_cause == "operator" or is_standard_operator_msg:
        is_term = task_stop_cause == "operator"
        title = (
            ("已手动终止" if is_term else "已暂停")
            if is_zh
            else ("Terminated" if is_term else "Paused")
        )
        detail = (
            ("会话已手动终止。" if is_term else "会话处于暂停待命状态。")
            if is_zh
            else ("Session terminated by operator." if is_term else "Session is paused.")
        )
        has_custom_note = bool(
            raw_multiline
            and not is_standard_operator_msg
            and ("\n" in raw_multiline or len(clean_raw) > 52)
        )
        return _diag(
            "operator",
            "stopped" if is_term else "paused",
            title,
            title,
            detail,
            trivial=not has_custom_note,
        )

    if fault_branches and all(
        "per-harness budget reached" in branch or any(kw in branch for kw in ROLLING_QUOTA_KEYWORDS)
        for branch in fault_branches
    ):
        member, model = parse_quota_stop_actor_and_model(raw)
        is_user_harness_cap = "per-harness budget reached" in lower
        current_epoch = time.time() if now_epoch is None else now_epoch
        _ = paused_at_epoch
        deterministic_reset, switched_ready = (
            (None, False) if (is_user_harness_cap or quota_inspection is None) else quota_inspection
        )

        eta: str | None = None
        reset_due = switched_ready
        auto_resume_ready = auto_resume_enabled if switched_ready else False
        if not switched_ready:
            if deterministic_reset is not None:
                rem = deterministic_reset - current_epoch
                if rem <= 0.0:
                    reset_due = True
                    auto_resume_ready = (
                        (-rem) >= QUOTA_AUTO_RESUME_GRACE_SECONDS if auto_resume_enabled else False
                    )
                else:
                    eta = format_compact_eta_seconds(rem)
            elif not is_user_harness_cap:
                eta = extract_quota_reset_hint(raw, now=current_epoch)

        actor_zh = format_member_actor_zh(member) if is_zh else ""
        who = (
            (f"{actor_zh} 使用的 {model}" if (actor_zh and model) else (model or "当前模型"))
            if is_zh
            else (f"{model} on {member}" if (member and model) else (model or "Active model"))
        )
        m_name = model or ("当前模型" if is_zh else "Active model")
        if switched_ready:
            title = "备用账号已就绪" if is_zh else "Healthy account active"
            short = (
                "备用账号已就绪，可恢复运行" if is_zh else "Healthy account active; ready to resume"
            )
            detail = (
                "当前后端已切换到可用账号，可直接恢复运行。"
                if is_zh
                else "Switched to a healthy account; ready to resume."
            )
            toast = "已切换到可用账号，可从断点恢复运行。" if is_zh else short + "."
        elif reset_due:
            title = "模型额度重置时间已到" if is_zh else "Quota reset window reached"
            short = (
                (f"{model} 额度预计已重置" if model else "额度预计已重置")
                if is_zh
                else (f"{model} quota reset ready" if model else "Quota reset ready")
            )
            detail = (
                (
                    f"{who} 预计额度重置时间已到，正在自动尝试恢复…"
                    if auto_resume_enabled
                    else f"{who} 预计额度重置时间已到。"
                )
                if is_zh
                else (
                    f"{who} passed its quota reset window; auto-resuming…"
                    if auto_resume_enabled
                    else f"{who} passed its quota reset window."
                )
            )
            toast = (
                (
                    f"{m_name} 预计额度重置时间已到，正在从断点恢复运行…"
                    if auto_resume_enabled
                    else f"{m_name} 预计额度重置时间已到，可恢复运行。"
                )
                if is_zh
                else (
                    f"{m_name} quota reset window reached; resuming…"
                    if auto_resume_enabled
                    else f"{m_name} quota reset window reached."
                )
            )
        else:
            title = "当前模型额度已用尽" if is_zh else "Model quota reached"
            eta_part = (f"（约 {eta} 后重置）" if is_zh else f" (resets in {eta})") if eta else ""
            short = (
                (f"{model} 额度已用尽{eta_part}" if model else f"{title}{eta_part}")
                if is_zh
                else (f"{model} quota reached{eta_part}" if model else f"{title}{eta_part}")
            )
            detail = (
                f"{who} 达到额度上限{eta_part}。"
                if is_zh
                else f"{who} hit its quota limit{eta_part}."
            )
            toast = (
                f"{m_name} 额度尚未重置{eta_part}，可换号或切换模型。"
                if is_zh
                else f"Out of quota: {model or 'active model'}{eta_part}."
            )

        return _diag(
            "quota",
            "paused_quota_ready" if reset_due else "paused_quota",
            short,
            title,
            detail,
            toast,
            exhausted_model=model or None,
            reset_eta=None if reset_due else eta,
            quota_reset_due=reset_due,
            auto_resume_ready=auto_resume_ready,
            actor_override=member or detected_actor,
        )

    if fault_branches and all(
        any(kw in branch for kw in AUTH_STOP_KEYWORDS) for branch in fault_branches
    ):
        title = "需要完成账号登录" if is_zh else "Sign-in required"
        detail = (
            "当前运行后端需要登录授权。" if is_zh else "The active backend requires authentication."
        )
        return _diag("auth", "paused_auth", title, title, detail)

    if fault_branches and all(
        any(
            kw in branch
            for kw in (
                "server_not_running",
                "turn interrupted",
                "failed to submit",
                "connection reset",
                "broken pipe",
            )
        )
        for branch in fault_branches
    ):
        sidebar_tok = "interrupted" if state_value == "interrupted" else "paused_fault"
        title = "终端连接曾中断" if is_zh else "Workspace connection interrupted"
        detail = (
            "终端重连期间中断了当前轮次，已完成节点与检查点均完好保留。"
            if is_zh
            else "An in-flight agent turn was interrupted on terminal disconnect; checkpoints are intact."
        )
        return _diag("fault", sidebar_tok, title, title, detail)

    sidebar_tok = (
        "failed"
        if state_value == "failed"
        else ("interrupted" if state_value == "interrupted" else "paused_fault")
    )
    title = "运行异常暂停" if is_zh else "Paused on runtime error"
    first_line = (
        strip_raw_json_diagnostics(raw_multiline.splitlines()[0]) if raw_multiline else clean_raw
    ) or clean_raw
    extra_count = max(0, len(raw_multiline.splitlines()) - 1) if raw_multiline else 0
    suffix = (
        (f" (+{extra_count} 项)" if is_zh else f" (+{extra_count} more)") if extra_count else ""
    )
    cap = max(28, 56 - len(suffix))
    short_raw = first_line if len(first_line) <= cap else f"{first_line[: cap - 3]}..."
    sep = "：" if is_zh else ": "
    short = f"{title}{sep}{short_raw}{suffix}" if short_raw else title
    if is_zh:
        prefix = "" if (not clean_raw or contains_cjk(clean_raw)) else "异常原因："
        detail = (
            f"{prefix}{first_line}（检查点已保存）。"
            if clean_raw
            else "运行过程中遇到临时异常，检查点已保存。"
        )
    else:
        detail = f"{first_line} (checkpoint saved)." if clean_raw else "Paused on runtime error."
    note = (
        "检查点已保存，修复或确认后可直接恢复运行。"
        if is_zh
        else "Checkpoint saved; ready to resume once inspected."
    )
    return PauseDiagnostic(
        "fault",
        sidebar_tok,
        short,
        title,
        detail,
        detail,
        full_detail=(f"{raw_multiline}\n\n{note}" if raw_multiline else detail).strip(),
        actor_member=detected_actor,
        has_more_detail=True,
    )


# ------------------------------------------------------------------
# Internal badge, model-lookup, and diagnostic formatting helpers
# ------------------------------------------------------------------


def clean_model_label(raw_model: str | None) -> str:
    """Normalize display or transcript model strings into clean canonical model IDs."""
    return normalize_model_and_effort(raw_model)[0]


def _truncate_badge_cells(text: str, max_cells: int) -> str:
    """Truncate `text` to `max_cells` display columns without splitting wide glyphs or leaving dangling `-`/`.`."""
    if cell_len(text) <= max_cells:
        return text
    if max_cells <= 1:
        return "…" if max_cells == 1 else ""
    fitted = Text(text, no_wrap=True)
    fitted.truncate(max_cells, overflow="ellipsis")
    plain = fitted.plain
    if plain.endswith("…"):
        stem = plain[:-1].rstrip("-_./ ")
        return f"{stem}…" if stem else "…"
    return plain.rstrip("-_./ ")


def _semantic_short_author(cleaned_author: str) -> str:
    """Abbreviate known role stems while keeping full `-<seat>-<gen>` suffixes ellipsis-free."""
    if (match := MEMBER_INDEX_SUFFIX_RE.match(cleaned_author)) is not None:
        stem, suffix = match.group(1), match.group(2)
        short_stem = AUTHOR_STEM_ALIASES.get(stem.lower())
        if short_stem:
            return f"{short_stem}{suffix}"
    return AUTHOR_STEM_ALIASES.get(cleaned_author.lower(), cleaned_author)


def compact_model_badge(raw_model: str | None, *, max_cells: int = 14) -> str:
    """Shorten a model ID (`gemini-4-neon` -> `neon`, `claude-opus-4-6` -> `opus-4.6`) for cards."""
    cleaned = clean_model_label(raw_model)
    if not cleaned:
        return ""
    lower = cleaned.lower()
    short = MODEL_BADGE_ALIASES.get(lower) or cleaned.removesuffix("-preview")
    if cell_len(short) > max_cells and short.lower().startswith("gemini-"):
        gem_short = "gem-" + short[7:]
        if cell_len(gem_short) <= max_cells or max_cells < 10:
            short = gem_short
    return _truncate_badge_cells(short, max_cells)


def compact_author_badge(raw_author: str | None, *, max_cells: int = 16) -> str:
    """Shorten a node author member or workgroup name while preserving full `-<seat>-<gen>` indices."""
    if not raw_author:
        return ""
    cleaned = raw_author.strip()
    if cell_len(cleaned) <= max_cells:
        return cleaned
    if max_cells <= 1:
        return "…" if max_cells == 1 else ""
    semantic = _semantic_short_author(cleaned)
    if cell_len(semantic) <= max_cells:
        return semantic
    if (match := MEMBER_INDEX_SUFFIX_RE.match(cleaned)) is not None:
        stem, suffix = match.group(1), match.group(2)
        short_stem = AUTHOR_STEM_ALIASES.get(stem.lower(), stem)
        suffix_cells = cell_len(suffix)
        if suffix_cells + 1 <= max_cells:
            stem_budget = max_cells - suffix_cells
            if cell_len(short_stem) <= stem_budget:
                return f"{short_stem}{suffix}"
            if short_stem and short_stem[0].isascii():
                return f"{short_stem[0]}{suffix}"
        bare_digits = suffix.lstrip("-_")
        if cell_len(bare_digits) <= max_cells:
            return bare_digits
    return _truncate_badge_cells(semantic, max_cells)


def resolve_node_author_name(item: ExplorationItem | None) -> str:
    """Return the workflow-neutral member (or workgroup fallback) that authored `item` in this session."""
    if item is None or item.reused_from:
        return ""
    if item.explorer_name:
        _, member = split_member_reference(item.explorer_name)
        if member:
            return member
    if (
        item.workgroup_name
        and (workgroup_name := item.workgroup_name.strip())
        and workgroup_name != "global"
    ):
        return workgroup_name
    return ""


def format_member_actor_zh(raw_member: str) -> str:
    """Format `explorers/explorer-7` or `global/coordinator` into natural Chinese (`探索者 explorer-7`)."""
    _, agent = split_member_reference(raw_member)
    if not agent:
        return ""
    role_title = infer_role_name(raw_member, {})
    role_zh = localize_role_noun(role_title, "zh")
    if role_zh and role_zh != role_title:
        return f"{role_zh} {agent}"
    return agent


def strip_raw_json_diagnostics(raw: str) -> str:
    """Remove raw JSON RPC payloads and ephemeral terminal pane IDs from user-facing messages."""
    return " ".join(_clean_multiline_diagnostics(raw).split()).strip(" :;,-")


def _clean_multiline_diagnostics(raw: str) -> str:
    """Strip ephemeral terminal pane IDs and raw JSON RPC blobs while preserving multi-line structure."""
    if not raw or not raw.strip():
        return ""
    no_term = re.sub(r"\bterm_[0-9_a-zA-Z]+\b", "", raw.replace("\r\n", "\n").replace("\r", "\n"))
    cleaned_lines: list[str] = []
    for line in no_term.splitlines():
        stripped = re.sub(r"\{[^{}\n]*(?:\{[^{}\n]*\}[^{}\n]*)*\}", "", line).rstrip()
        if stripped.strip():
            cleaned_lines.append(stripped)
        elif cleaned_lines and cleaned_lines[-1] != "":
            cleaned_lines.append("")
    return "\n".join(cleaned_lines).strip()


def extract_pause_actor_member(raw_text: str) -> str | None:
    """Extract a canonical `<workgroup>/<agent>` team member identifier from raw pause/fault text."""
    if not raw_text:
        return None
    for match in ACTOR_MEMBER_TOKEN_RE.finditer(raw_text):
        workgroup, agent = match.group(1), match.group(2)
        if (
            workgroup == "global"
            or workgroup in WORKGROUP_NAMES_EN
            or bool(AUTO_WORKGROUP_RE.match(workgroup))
            or (workgroup.endswith("s") and "-" in agent and agent.rsplit("-", 1)[-1].isdigit())
        ):
            return f"{workgroup}/{agent}"
    quota_member, _ = parse_quota_stop_actor_and_model(raw_text)
    return quota_member if (quota_member and "/" in quota_member) else None
