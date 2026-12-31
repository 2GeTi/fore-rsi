# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display status badges, colors, model labels, pause classification, and EN/ZH translations."""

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

from forersi import reporting as _rep
from forersi.agent_runtimes import account_profiles as _ap
from forersi.agent_runtimes.usage import store as _store
from forersi.agent_runtimes.usage.saved_transcript import normalize_model_and_effort
from forersi.config import UiLanguage
from forersi.utils.math_text import contains_cjk
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationItemStatus
from forersi.workflow_runtimes.handoffs import quota_recovery as _qr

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
    "LiveItemSubphase",
    "PauseDiagnostic",
    "bilingual_text",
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
        if self.kind == "fault":
            return COLOR_ROSE
        if self.kind == "spend_pause":
            return COLOR_SKY
        if self.kind == "quota" and self.quota_reset_due:
            return COLOR_GREEN
        return COLOR_AMBER if self.kind in ("quota", "auth", "budget", "deadline") else COLOR_SLATE

    @property
    def glyph(self) -> str:
        if self.kind == "spend_pause":
            return "⏸"
        if self.kind == "quota" and self.quota_reset_due:
            return "●"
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
    {"selecting", "pending_confirmation", "approved", "exploring", "experimenting"}
)
STATUS_STYLES: dict[DisplayStatus, tuple[str, str]] = {
    "selecting": ("Selecting", COLOR_BLUE),
    "pending_confirmation": ("Queued for review", COLOR_SKY),
    "approved": ("Approved", COLOR_GREEN),
    "rejected": ("Rejected", "default"),
    "exploring": ("Exploring", COLOR_BLUE),
    "queued_for_experiment": ("Queued for experiment", COLOR_AMBER),
    "experimenting": ("Experimenting", COLOR_SKY),
    "blocked": ("Blocked", COLOR_LAVENDER),
    "reference": ("Reference", COLOR_SKY),
    "retired": ("Not adopted", "default"),
    "mature": ("Mature", COLOR_GREEN),
}
_WORKGROUP_LABELS: dict[str, tuple[str, str]] = {
    "global": ("Global", "全局"),
    "explorers": ("Explorers", "探索组"),
    "experimenters": ("Experimenters", "实验组"),
    "checkers": ("Checkers", "审查组"),
    "watchdogs": ("Watchdogs", "巡检组"),
    "auditors": ("Auditors", "稽核组"),
    "verifiers": ("Verifiers", "核验组"),
    "supervisors": ("Supervisors", "监督组"),
    "maintainers": ("Maintainers", "维护组"),
    "designers": ("Designers", "设计组"),
    "knowledge": ("Knowledge", "知识组"),
    "knowledges": ("Knowledge", "知识组"),
}
_KNOWLEDGE_CATEGORIES: dict[str, tuple[str | None, str]] = {
    "evaluation": (None, "评测与实验基建"),
    "speculative decoding": (None, "投机解码"),
    "attention and kda": ("Attention and KDA", "注意力与线性注意力"),
    "disaggregated 1p2d": ("Disaggregated 1P2D", "1P2D 分离式推理"),
    "moe and ep": ("MoE and EP", "MoE 与专家并行"),
    "memory and kv cache": ("Memory and KV Cache", "显存与 KV 缓存"),
    "quantization": (None, "量化与数值精度"),
    "parallelism": (None, "分布式与并行策略"),
    "scheduling": (None, "批调度与流水线"),
    "communication": (None, "跨卡与跨机通信"),
    "profiling": (None, "性能剖析与诊断"),
    "compilation": (None, "图捕获与编译优化"),
    "engineering": (None, "工程与代码演进"),
    "architecture": (None, "架构设计"),
    "kernels": (None, "算子与内核"),
    "workflow": (None, "工作流机制"),
    "optimization": (None, "性能优化"),
    "algorithms": (None, "算法与数学结构"),
    "systems": (None, "系统与运行时"),
}
_PROVISIONAL_STEPS: dict[str, tuple[str, str, str]] = {
    "select_direction": ("Selecting direction", "Selecting", "选方向"),
    "reflect": ("Reflecting", "Reflecting", "反思复盘"),
    "study": ("Studying sources", "Studying", "调研学习"),
    "study_primary": ("Studying sources", "Studying", "调研学习"),
    "study_framework": ("Studying sources", "Studying", "调研学习"),
    "study_environment": ("Studying sources", "Studying", "调研学习"),
    "survey_and_screen": ("Studying sources", "Studying", "调研学习"),
    "prepare_baseline": ("Preparing baseline", "Baseline", "准备基线"),
    "bootstrap_baseline": ("Preparing baseline", "Baseline", "准备基线"),
    "adopt_reference": ("Checking references", "References", "评估引用"),
    "check_reference_adoption": ("Checking references", "References", "评估引用"),
    "scope_and_design": ("Scoping design", "Scoping", "摸底设计"),
    "work": ("Implementing", "Implementing", "代码实现"),
    "implement_slice_and_verify": ("Implementing", "Implementing", "代码实现"),
    "implement_and_probe": ("Implementing", "Implementing", "代码实现"),
    "settle_turn": ("Settling turn", "Settling", "结项收口"),
    "diagnose_inner": ("Diagnosing run", "Diagnosing", "诊断内层"),
    "evolve_or_observe": ("Evolving workflow", "Evolving", "演进流程"),
    "supervise": ("Supervising inner run", "Supervising", "督导演进"),
    "author_knowledge": ("Authoring knowledge", "Authoring", "撰写知识"),
}
MODEL_BADGE_ALIASES = {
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
_AUTHOR_STEMS = {
    "explorer": "exp",
    "experimenter": "eval",
    "coordinator": "coord",
    "supervisor": "sup",
    "watchdog": "wd",
    "checker": "chk",
    "maintainer": "maint",
    "auditor": "aud",
    "verifier": "ver",
    "designer": "des",
    "knowledge": "kb",
}
_BASE_SNAP_RE = re.compile(r"^Baseline workflow snapshot \((.+)\)\.?$")
_DEPLOY_INNER_RE = re.compile(r"^Deployed onto inner session `?([^`.]+?)`?\.?$")
_AUDIT_NODES_RE = re.compile(r"^Auditing (\d+) node\(s\) in `?([^`.]+?)`?\.?$")
_IDX_SFX_RE = re.compile(r"^(.+?)((?:[-_]\d+)+)$")
_AUTO_WG_RE = re.compile(r"^workgroup-\d+$")
_FAULT_SPLIT_RE = re.compile(r"(?m)^(?=\[\d+/\d+\]\s)")
_BUDGET_FIGURES_RE = re.compile(r"\(([^()]*\d[^()]*)\)")
_ACTOR_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])([a-z][a-z0-9_-]{1,31})/([a-z][a-z0-9_]*(?:-\d+)*)(?![A-Za-z0-9_./-])"
)
_DISCONN_KW = (
    "server_not_running",
    "turn interrupted",
    "failed to submit",
    "connection reset",
    "broken pipe",
)


def measurement_parent_gains(
    item: ExplorationItem,
    measurement: ExperimentMetricResult,
    *,
    baselines: Mapping[_rep.ComparisonKey, _rep.MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
    allow_reference: bool = False,
) -> list[float]:
    key = _rep.comparison_key(measurement)
    allowed = ("valid", "reference") if allow_reference else ("valid",)
    gains, seen_roots = [], set()
    for dpid in dict.fromkeys(item.parent_exploration_ids):
        if (
            ctrl := next((c for c in measurement.parents if c.exploration_id == dpid), None)
        ) is not None:
            if (
                d := _rep.relative_improvement_percent(
                    measurement, ctrl.value, allow_reference=allow_reference
                )
            ) is not None:
                gains.append(d)
            continue
        q, vis = [dpid], set()
        while q:
            pid = q.pop(0)
            if pid in vis:
                continue
            vis.add(pid)
            ref_v: float | None = None
            if pid == _rep.BASELINE_ID:
                if (b := baselines.get(key)) is not None:
                    ref_v = b.value
            elif (anc := items_by_id.get(pid)) is not None:
                m = next(
                    (
                        x
                        for x in anc.measurements
                        if _rep.comparison_key(x) == key
                        and x.status in allowed
                        and x.value is not None
                    ),
                    None,
                )
                if m is not None:
                    ref_v = m.value
                else:
                    q.extend(anc.parent_exploration_ids)
            if ref_v is not None and pid not in seen_roots:
                seen_roots.add(pid)
                if (
                    d := _rep.relative_improvement_percent(
                        measurement, ref_v, allow_reference=allow_reference
                    )
                ) is not None:
                    gains.append(d)
    return gains


def classify_measurement_gain(
    item: ExplorationItem,
    measurement: ExperimentMetricResult,
    *,
    baselines: Mapping[_rep.ComparisonKey, _rep.MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
) -> GainTier:
    if (
        item.exploration_id == _rep.BASELINE_ID
        or measurement.status != "valid"
        or measurement.value is None
    ):
        return "neutral"
    bg = _rep.improvement_percent(measurement, baselines.get(_rep.comparison_key(measurement)))
    pg = measurement_parent_gains(item, measurement, baselines=baselines, items_by_id=items_by_id)
    return gain_tier(min(pg) if pg else bg, bg)


def gain_tier(primary_gain: float | None, baseline_gain: float | None) -> GainTier:
    lost = baseline_gain is not None and baseline_gain < -0.05
    if primary_gain is not None and primary_gain > 0.05:
        return "parent_only" if lost else "parent"
    if primary_gain is not None and primary_gain < -0.05:
        return "regressed"
    if baseline_gain is not None and baseline_gain > 0.05:
        return "baseline_only"
    return "regressed" if lost else "neutral"


def gain_tier_styles(tier: GainTier, *, is_reference: bool) -> tuple[str, str]:
    if is_reference:
        if tier in ("parent", "parent_only"):
            return COLOR_AMBER, f"bold {COLOR_AMBER}"
        return COLOR_AMBER, (COLOR_ROSE if tier == "regressed" else COLOR_AMBER)
    if tier in ("parent", "parent_only"):
        return COLOR_GREEN, f"bold {COLOR_GREEN}"
    if tier == "baseline_only":
        return COLOR_LIME, COLOR_LIME
    return (COLOR_ROSE, COLOR_ROSE) if tier == "regressed" else (COLOR_SKY, COLOR_SKY)


def resolve_node_display_color(
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    *,
    baselines: Mapping[_rep.ComparisonKey, _rep.MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
) -> str:
    if item is None or status is None:
        return "default"
    if item.exploration_id == _rep.BASELINE_ID and status in ("mature", "approved"):
        return COLOR_LAVENDER
    if status not in ("mature", "approved"):
        return STATUS_STYLES[status][1]
    valids = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    if not valids:
        return COLOR_GREEN
    tiers = {
        classify_measurement_gain(item, m, baselines=baselines, items_by_id=items_by_id)
        for m in valids
    }
    return (
        COLOR_GREEN
        if "parent" in tiers
        else (COLOR_LIME if ("baseline_only" in tiers or "parent_only" in tiers) else "default")
    )


def translate(text: str, language: UiLanguage) -> str:
    return ZH_TRANSLATIONS.get(text, text) if language == "zh" else text


def bilingual_text(is_zh: bool, zh: str, en: str) -> str:
    """Return `zh` when `is_zh` is True, otherwise `en`."""
    return zh if is_zh else en


def display_harness_badge(harness_name: str) -> str:
    c = harness_name.strip().lower()
    return (
        "agy"
        if c in ("antigravity", "agy")
        else ("claude" if c in ("claude_code", "claude") else (c or "default"))
    )


def compact_metric_unit(unit: str) -> str:
    return (
        unit.strip()
        .replace("tokens/s", "tok/s")
        .replace("token/s", "tok/s")
        .replace("ms/token", "ms/tok")
    )


def clean_model_label(raw_model: str | None) -> str:
    return normalize_model_and_effort(raw_model)[0]


def format_model_effort_badge(
    raw_model: str | None, raw_effort: str | None = None, *, max_cells: int | None = None
) -> str:
    model, eff = normalize_model_and_effort(raw_model, raw_effort)
    if not model:
        return "" if not eff else (eff if max_cells is None else _trunc_cells(eff, max_cells))
    for base in (model, compact_model_badge(model, max_cells=max_cells or 64)):
        for sep in ("  ", " "):
            cand = f"{base}{sep}{eff}" if eff else base
            if max_cells is None or cell_len(cand) <= max_cells:
                return cand
    sm = compact_model_badge(model, max_cells=max_cells or 14)
    return _trunc_cells(f"{sm} {eff}" if eff else sm, max_cells or 14)


def localize_workgroup_name(
    workgroup: str, language: UiLanguage, *, role: str | None = None
) -> str:
    c = workgroup.strip()
    if not c:
        return ""
    if "/" in c:
        p, t = c.rsplit("/", 1)
        return f"{p}/{localize_workgroup_name(t, language, role=role)}"
    if role and _AUTO_WG_RE.match(c):
        c = f"{role.lower()}s"
    if (pair := _WORKGROUP_LABELS.get(c.lower())) is not None:
        return pair[1] if language == "zh" else pair[0]
    if language == "zh":
        rr = role or _store.infer_role_name(c.lower().rstrip("s"), {})
        tr = translate(rr, language)
        return f"{tr}组" if tr != rr else c
    return c


def localize_knowledge_category(category_title: str, language: UiLanguage) -> str:
    c = category_title.strip()
    pair = _KNOWLEDGE_CATEGORIES.get(c.lower().replace("-", " "))
    return c if pair is None else (pair[1] if language == "zh" else (pair[0] or c))


def localize_system_summary(text: str, language: UiLanguage) -> str:
    if language != "zh" or not text:
        return text
    s = text.strip()
    if s == "Registered starting workflow baseline #0.":
        return "已登记初始工作流基线 #0。"
    if m := _BASE_SNAP_RE.match(s):
        return f"基线工作流快照（{m.group(1)}）。"
    if m := _DEPLOY_INNER_RE.match(s):
        return f"已部署至内层会话 `{m.group(1)}`。"
    if m := _AUDIT_NODES_RE.match(s):
        return f"正在审查 `{m.group(2)}` 中的 {m.group(1)} 个节点。"
    return text


def provisional_step_label(step: str, language: UiLanguage, *, mini: bool = False) -> str:
    c = step.strip().lower()
    if sp := _PROVISIONAL_STEPS.get(c):
        return (sp[2] if language == "zh" else sp[1]) if mini else translate(sp[0], language)
    words = [w for w in c.replace("-", "_").split("_") if w]
    return " ".join(words).capitalize() if words else translate("Selecting direction", language)


def compact_node_owner_badge(
    app: Any, item: ExplorationItem | None, *, max_cells: int = 28, include_account: bool = False
) -> str:
    acct = (
        resolve_node_role_account(app, item, "explorer")
        if (include_account and is_multi_account_session(app))
        else ""
    )
    peers = collect_session_account_peer_labels(app) if acct else ()
    author = ""
    if item and not item.reused_from:
        author = (
            _store.split_member_reference(item.explorer_name)[1] if item.explorer_name else ""
        ) or (
            item.workgroup_name.strip()
            if (item.workgroup_name and item.workgroup_name.strip() != "global")
            else ""
        )
    return _format_owner_model_badge(
        author,
        resolve_node_role_model(app, item, "explorer"),
        max_cells=max_cells,
        raw_account=acct,
        peer_labels=peers,
    )


def compact_provisional_owner_badge(
    agent_name: str, raw_model: str | None, *, max_cells: int = 28
) -> str:
    _, bare = _store.split_member_reference(agent_name)
    return _format_owner_model_badge((bare or agent_name).strip(), raw_model, max_cells=max_cells)


def format_compact_account_handle(
    raw_label: str | None, *, max_cells: int = 16, peer_labels: Sequence[str] = ()
) -> str:
    c = (raw_label or "").strip()
    if not c or max_cells < 4:
        return ""
    if c.startswith("API "):
        kb = c.removeprefix("API ").strip()
        full = f"API {kb}" if kb else "API"
        if cell_len(full) <= max_cells:
            return full
        short = f"key…{kb[-4:]}" if len(kb) >= 4 else (f"key…{kb}" if kb else "API")
        return _trunc_cells(short, max_cells)
    self_s = c.lstrip("@")
    loc, has_at, dom = self_s.partition("@")
    peers = [
        p.strip().lstrip("@")
        for p in peer_labels
        if p and p.strip() and p.strip().lstrip("@").lower() != self_s.lower()
    ]
    same_loc = bool(
        has_at
        and loc
        and dom
        and any(
            pa and pl.lower() == loc.lower() and pd.lower() != dom.lower()
            for pl, pa, pd in (p.partition("@") for p in peers)
        )
    )
    stem, pfx = (
        (f"{loc}@{dom.split('.', 1)[0] or dom}", "")
        if same_loc
        else (loc if (has_at and loc) else self_s, "@")
    )
    full = f"{pfx}{stem}"
    if cell_len(full) <= max_cells or max_cells - len(pfx) <= 3:
        return _trunc_cells(full, max_cells)
    budget = max_cells - len(pfx)
    digs = len(stem) - len(stem.rstrip("0123456789"))
    sl = stem.lower()
    div = 0
    for p in peers:
        ps = (p.partition("@")[0] if ("@" in p and not same_loc) else p).lower()
        cm = next(
            (i for i, (a, b) in enumerate(zip(sl, ps, strict=False)) if a != b),
            min(len(sl), len(ps)),
        )
        if 3 <= cm < len(stem):
            div = max(div, len(stem) - cm)
    kt = min(max(2, budget - 3), max(2, digs, div, min(3, budget // 3))) if budget >= 5 else 1
    tail = _slice_cells(stem, kt, True).lstrip("._-/ ") or _slice_cells(stem, max(1, kt), True)
    hb = max(1, budget - 1 - cell_len(tail))
    head = _slice_cells(stem, hb, False).rstrip("._-/ ") or _slice_cells(stem, hb, False)
    return _trunc_cells(f"{pfx}{head}…{tail}", max_cells)


def compact_model_badge(raw_model: str | None, *, max_cells: int = 14) -> str:
    c = clean_model_label(raw_model)
    if not c:
        return ""
    s = MODEL_BADGE_ALIASES.get(c.lower()) or c.removesuffix("-preview")
    if cell_len(s) > max_cells and s.lower().startswith("gemini-"):
        gs = "gem-" + s[7:]
        if cell_len(gs) <= max_cells or max_cells < 10:
            s = gs
    return _trunc_cells(s, max_cells)


def compact_author_badge(raw_author: str | None, *, max_cells: int = 16) -> str:
    c = (raw_author or "").strip()
    if not c or cell_len(c) <= max_cells:
        return c
    if max_cells <= 1:
        return "…" if max_cells == 1 else ""
    sem = _short_author(c)
    if cell_len(sem) <= max_cells:
        return sem
    if m := _IDX_SFX_RE.match(c):
        st, sfx = _short_stem(m.group(1)), m.group(2)
        if cell_len(sfx) + 1 <= max_cells:
            if cell_len(st) <= max_cells - cell_len(sfx):
                return f"{st}{sfx}"
            if st and st[0].isascii():
                return f"{st[0]}{sfx}"
        if cell_len(bare := sfx.lstrip("-_")) <= max_cells:
            return bare
    return _trunc_cells(sem, max_cells)


def is_multi_account_session(app: Any) -> bool:
    snap = getattr(app, "team_snapshot", None)
    if snap is None:
        return False
    if any(
        getattr(p, "enabled_count", 0) >= 2
        or len({pid for _, pid in getattr(p, "seat_bindings", ()) if pid}) >= 2
        for p in getattr(snap, "oauth_pools", ()) or ()
    ):
        return True
    return (
        len(
            {
                m.account_profile
                for m in getattr(snap, "members", ())
                if getattr(m, "account_profile", None)
            }
        )
        >= 2
    )


def collect_session_account_peer_labels(app: Any) -> tuple[str, ...]:
    snap = getattr(app, "team_snapshot", None)
    if snap is None:
        return ()
    labels, seen = [], set()

    def _add(v: str) -> None:
        if v and v.lower() not in seen:
            seen.add(v.lower())
            labels.append(v)

    for p in getattr(snap, "oauth_pools", ()) or ():
        lmap = {
            str(pid).strip(): str(lbl).strip()
            for pid, lbl in getattr(p, "enabled_profiles", ())
            if pid and str(lbl or "").strip()
        }
        for lbl in lmap.values():
            _add(lbl)
        for _, apid in getattr(p, "assignments", ()):
            k = str(apid).strip() if apid else ""
            _add(lmap.get(k) or k)
    for m in getattr(snap, "members", ()):
        _add(str(getattr(m, "account_label", "") or "").strip())
    return tuple(labels)


def resolve_member_account_label(
    app: Any, workgroup_name: str | None, agent_name: str | None
) -> str:
    raw_ag = (agent_name or "").strip()
    snap = getattr(app, "team_snapshot", None)
    if not raw_ag or snap is None:
        return ""
    w_ag, bare = _store.split_member_reference(raw_ag)
    rwg = (workgroup_name or "").strip()
    cg, ca, ba, bf = _ap.normalize_member_base_seat(
        _store.split_member_reference(rwg)[1] or rwg or w_ag, bare or raw_ag
    )
    base_hit = ""
    for m in getattr(snap, "members", ()):
        ml = str(getattr(m, "account_label", "") or "").strip()
        if not ml:
            continue
        mw, ma = (
            str(getattr(m, "workgroup", "") or "").strip(),
            str(getattr(m, "agent", "") or "").strip(),
        )
        if ma == (bare or raw_ag) and (not cg or mw.lower() == cg):
            return ml
        _, _, mba, mbf = _ap.normalize_member_base_seat(mw, ma)
        if (mbf == bf or (not cg and mba == ba)) and (
            not base_hit or getattr(m, "state", "") != "retired"
        ):
            base_hit = ml
    if base_hit:
        return base_hit
    for p in getattr(snap, "oauth_pools", ()) or ():
        lmap, bnd = dict(getattr(p, "enabled_profiles", ())), dict(getattr(p, "seat_bindings", ()))
        for k in (f"{cg}/{ca}" if cg else ca, bf, ca, ba):
            if k and (pid := bnd.get(k)):
                return lmap.get(pid, pid)
        if tok := _ap.match_seat_assignment(
            dict(getattr(p, "assignments", ())),
            clean_group=cg,
            clean_agent=ca,
            base_agent=ba,
            base_full_seat=bf,
        ):
            return lmap.get(tok, tok)
    return ""


def resolve_node_role_account(
    app: Any, item: ExplorationItem | None, role: Literal["explorer", "checker", "experimenter"]
) -> str:
    if (
        item is None
        or (role == "explorer" and item.reused_from)
        or not (raw_ag := getattr(item, f"{role}_name"))
    ):
        return ""
    return resolve_member_account_label(
        app, (item.workgroup_name or "explorers") if role == "explorer" else f"{role}s", raw_ag
    )


def resolve_node_role_model(
    app: Any, item: ExplorationItem | None, role: Literal["explorer", "checker", "experimenter"]
) -> str:
    if item is None:
        return ""
    if direct := getattr(item, f"{role}_model"):
        return clean_model_label(direct)
    if role == "explorer" and item.reused_from:
        refs = getattr(app, "reference_models", None)
        return clean_model_label(refs.get(item.reused_from) if refs else None)
    if not (raw_ag := getattr(item, f"{role}_name")):
        return ""
    wh, bare = _store.split_member_reference(raw_ag)
    ewg, cands = (
        wh or ((item.workgroup_name or "explorers") if role == "explorer" else f"{role}s"),
        {bare, raw_ag.strip()} - {""},
    )
    if tm := _lookup_team_attr(app, cands, ewg, "model"):
        return clean_model_label(tm)
    if (usage := getattr(app, "usage_summary", None)) is not None:
        fb = ""
        for m in usage.members:
            if m.agent not in cands:
                continue
            cand = clean_model_label(
                max(m.by_model.items(), key=lambda kv: kv[1].total_tokens)[0]
                if m.by_model
                else (m.models[0] if m.models else "")
            )
            if cand and (not ewg or m.workgroup == ewg):
                return cand
            fb = fb or cand
        return fb
    return ""


def resolve_node_agent_role(
    app: Any, agent_name: str | None, workgroup_name: str | None, fallback_role: str
) -> str:
    if not agent_name:
        return fallback_role
    wh, bare = _store.split_member_reference(agent_name)
    cands = {bare, agent_name.strip()} - {""}
    if tr := _lookup_team_attr(app, cands, workgroup_name or wh or None, "role"):
        return _store.infer_role_name(tr, {}) if "/" in tr else tr
    if (usage := getattr(app, "usage_summary", None)) is not None:
        for m in usage.members:
            if m.agent in cands and m.role:
                return _store.infer_role_name(m.role, {}) if "/" in m.role else m.role
    return _store.infer_role_name(agent_name, {}) or fallback_role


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
    _ = paused_at_epoch
    zh = language == "zh"
    if ssh_disconnect_error and (ss := ssh_disconnect_error.strip()):
        return _diagnose_ssh(ss, zh)
    if task_stop_cause is None and state_value in (None, "running", "unknown"):
        return None

    prim = task_stop_reason or stop_reason or ""
    blocks: list[str] = []
    for c in (prim, stop_reason if task_stop_reason else None, task_stop_evidence):
        if c and (cl := _clean_multiline(c)) and not any(cl in b for b in blocks):
            blocks.append(cl)
    raw_ml, raw = "\n\n".join(blocks), " ".join(prim.split()).strip()
    low, clean_raw = raw.lower(), strip_raw_json_diagnostics(raw)
    branches = [
        " ".join(b.split()).lower() for b in _FAULT_SPLIT_RE.split(prim.strip()) if b.strip()
    ] or ([low] if low else [])
    actor = extract_pause_actor_member(raw_ml or raw)

    def _mk(
        kind: PauseKind,
        tok: str,
        short: str,
        title: str,
        detail: str,
        toast: str | None = None,
        *,
        model: str | None = None,
        eta: str | None = None,
        due: bool = False,
        auto: bool = False,
        actor_ov: str | None = None,
        trivial: bool = False,
    ) -> PauseDiagnostic:
        if kind == "fault":
            fb = (
                f"{raw_ml}\n\n{detail}" if (raw_ml and raw_ml not in detail) else (raw_ml or detail)
            )
        elif raw_ml and not trivial and raw_ml not in (detail, short):
            fb = f"{detail}\n\n{'原始说明：' if zh else 'Raw diagnostic:'}\n{raw_ml}"
        else:
            fb = detail
        more = not trivial and bool(
            kind == "fault"
            or "\n" in fb
            or len(clean_raw) > 52
            or "..." in short
            or (task_stop_evidence and task_stop_evidence.strip())
        )
        return PauseDiagnostic(
            kind,
            tok,
            short,
            title,
            detail,
            detail if toast is None else toast,
            model,
            eta,
            due,
            auto,
            fb.strip(),
            actor_ov or actor,
            more,
        )

    if task_stop_cause == "deadline":
        figs = _extract_budget_figures(clean_raw)
        t = "运行时间已达上限" if zh else "Time budget reached"
        sh = f"{t} ({figs})" if figs else t
        dt = (
            (f"已达到设定的运行时间上限（{figs}）。" if figs else "已达到设定的运行时间上限。")
            if zh
            else (clean_raw or "Configured time limit reached.")
        )
        return _mk("deadline", "stopped_deadline", sh, t, dt)
    if task_stop_cause == "budget":
        figs = _extract_budget_figures(clean_raw)
        t = "预算已达上限" if zh else "Cost / token budget reached"
        base_sh = "预算已达上限" if zh else "Budget limit reached"
        sh = f"{base_sh} ({figs})" if figs else base_sh
        dt = (
            (
                f"已达到设定的费用或 Token 上限（{figs}）。"
                if figs
                else "已达到设定的费用或 Token 上限。"
            )
            if zh
            else (clean_raw or "Configured cost or token budget reached.")
        )
        return _mk("budget", "stopped_budget", sh, t, dt)
    if task_stop_cause == "condition":
        t = "已达标停止" if zh else "Stop condition met"
        return _mk("condition", "stopped_condition", t, t, clean_raw or t)
    if state_value == "completed":
        t = "任务已完成" if zh else "Session completed"
        msg = "工作流已正常结项。" if (zh and not contains_cjk(clean_raw)) else (clean_raw or t)
        return _mk(
            "completed",
            "completed",
            t,
            t,
            msg,
            trivial=not raw_ml or ("\n" not in raw_ml and len(clean_raw) <= 52),
        )
    if spend_checkpoint_pause is not None and task_stop_cause is None:
        sp, tg = spend_checkpoint_pause
        t = "已按约定在复盘节点暂停" if zh else "Paused at review spend checkpoint"
        sh = f"{'已达复盘暂停点' if zh else 'Spend checkpoint'} (${sp:.2f} / ${tg:.2f})"
        dt = (
            f"累计费用已达 ${sp:.2f}（预设复盘暂停点 ${tg:.2f}），审阅后可直接恢复运行。"
            if zh
            else f"Spent ${sp:.2f} reached the review checkpoint (${tg:.2f}); ready to resume after inspection."
        )
        return _mk("spend_pause", "paused", sh, t, dt)
    is_op = _qr.is_controlled_operator_stop_reason(raw)
    if task_stop_cause == "operator" or is_op:
        term = task_stop_cause == "operator"
        t = ("已手动终止" if term else "已暂停") if zh else ("Terminated" if term else "Paused")
        dt = (
            ("会话已手动终止。" if term else "会话处于暂停待命状态。")
            if zh
            else ("Session terminated by operator." if term else "Session is paused.")
        )
        return _mk(
            "operator",
            "stopped" if term else "paused",
            t,
            t,
            dt,
            trivial=not (raw_ml and not is_op and ("\n" in raw_ml or len(clean_raw) > 52)),
        )
    if branches and all(
        "per-harness budget reached" in b or any(k in b for k in _qr.ROLLING_QUOTA_KEYWORDS)
        for b in branches
    ):
        return _diagnose_quota(
            raw, low, zh, now_epoch, auto_resume_enabled, quota_inspection, actor, _mk
        )
    if branches and all(any(k in b for k in _qr.AUTH_STOP_KEYWORDS) for b in branches):
        t = "需要完成账号登录" if zh else "Sign-in required"
        return _mk(
            "auth",
            "paused_auth",
            t,
            t,
            "当前运行后端需要登录授权。" if zh else "The active backend requires authentication.",
        )
    if branches and all(any(k in b for k in _DISCONN_KW) for b in branches):
        t = "终端连接曾中断" if zh else "Workspace connection interrupted"
        dt = (
            "终端重连期间中断了当前轮次，已完成节点与检查点均完好保留。"
            if zh
            else "An in-flight agent turn was interrupted on terminal disconnect; checkpoints are intact."
        )
        return _mk(
            "fault", "interrupted" if state_value == "interrupted" else "paused_fault", t, t, dt
        )

    tok = (
        "failed"
        if state_value == "failed"
        else ("interrupted" if state_value == "interrupted" else "paused_fault")
    )
    t = "运行异常暂停" if zh else "Paused on runtime error"
    fl = (strip_raw_json_diagnostics(raw_ml.splitlines()[0]) if raw_ml else clean_raw) or clean_raw
    ex = max(0, len(raw_ml.splitlines()) - 1) if raw_ml else 0
    sfx = (f" (+{ex} 项)" if zh else f" (+{ex} more)") if ex else ""
    cap = max(28, 56 - len(sfx))
    sh_r = fl if len(fl) <= cap else f"{fl[: cap - 3]}..."
    sh = f"{t}{'：' if zh else ': '}{sh_r}{sfx}" if sh_r else t
    dt = (
        (
            f"{'' if (not clean_raw or contains_cjk(clean_raw)) else '异常原因：'}{fl}（检查点已保存）。"
            if clean_raw
            else "运行过程中遇到临时异常，检查点已保存。"
        )
        if zh
        else (f"{fl} (checkpoint saved)." if clean_raw else "Paused on runtime error.")
    )
    note = (
        "检查点已保存，修复或确认后可直接恢复运行。"
        if zh
        else "Checkpoint saved; ready to resume once inspected."
    )
    return PauseDiagnostic(
        "fault",
        tok,
        sh,
        t,
        dt,
        dt,
        full_detail=(f"{raw_ml}\n\n{note}" if raw_ml else dt).strip(),
        actor_member=actor,
        has_more_detail=True,
    )


def _diagnose_ssh(ss: str, zh: bool) -> PauseDiagnostic:
    tgt, rname, err = "", "", ss
    if ss.startswith("{"):
        with suppress(json.JSONDecodeError, TypeError, ValueError):
            if isinstance(p := json.loads(ss), dict):
                tgt, rname, err = (
                    str(p.get("ssh_target") or "").strip(),
                    str(p.get("remote_session") or "").strip(),
                    str(p.get("error") or "").strip() or ss,
                )
    t = f"{'SSH 远端连接已断开' if zh else 'SSH stream disconnected'}{f' ({tgt})' if tgt else ''}"
    ce = " ".join(err.split())
    sh = f"{t}{'：' if zh else ': '}{ce if len(ce) <= 44 else ce[:41] + '...'}" if ce else t
    dt = f"{ce}（后台正在自动尝试重连）。" if zh else f"{ce} (reconnecting in background)."
    note = (
        "本机查看器正在后台退避重连，远端会话与实验不会因本机断流而终止。"
        if zh
        else "The local viewer is retrying the SSH stream in the background; remote execution continues undisturbed."
    )
    cmd = (
        f"\n{'手动重连命令：' if zh else 'Manual reconnect command: '}forersi --ssh {tgt} --session {rname}"
        if (tgt and rname)
        else ""
    )
    return PauseDiagnostic(
        "fault",
        "interrupted",
        sh,
        t,
        dt,
        dt,
        full_detail=f"{err}\n\n{note}{cmd}".strip(),
        has_more_detail=True,
    )


def _diagnose_quota(
    raw: str,
    low: str,
    zh: bool,
    now_ep: float | None,
    auto_en: bool,
    q_insp: tuple[float | None, bool] | None,
    actor: str | None,
    mk: Any,
) -> PauseDiagnostic:
    mem, mod = _qr.parse_quota_stop_actor_and_model(raw)
    cap = "per-harness budget reached" in low
    now = time.time() if now_ep is None else now_ep
    det, sw = (None, False) if (cap or q_insp is None) else q_insp
    eta, due, ready = None, sw, auto_en if sw else False
    if not sw:
        if det is not None:
            rem = det - now
            if rem <= 0.0:
                due, ready = (
                    True,
                    (-rem) >= _qr.QUOTA_AUTO_RESUME_GRACE_SECONDS if auto_en else False,
                )
            else:
                eta = _qr.format_compact_eta_seconds(rem)
        elif not cap:
            eta = _ap.extract_quota_reset_hint(raw, now=now)
    az = _actor_zh(mem) if zh else ""
    who = (
        (f"{az} 使用的 {mod}" if (az and mod) else (mod or "当前模型"))
        if zh
        else (f"{mod} on {mem}" if (mem and mod) else (mod or "Active model"))
    )
    mn = mod or ("当前模型" if zh else "Active model")
    if sw:
        t, sh = (
            ("备用账号已就绪", "备用账号已就绪，可恢复运行")
            if zh
            else ("Healthy account active", "Healthy account active; ready to resume")
        )
        dt, tst = (
            ("当前后端已切换到可用账号，可直接恢复运行。", "已切换到可用账号，可从断点恢复运行。")
            if zh
            else ("Switched to a healthy account; ready to resume.", sh + ".")
        )
    elif due:
        t = "模型额度重置时间已到" if zh else "Quota reset window reached"
        sh = (
            (f"{mod} 额度预计已重置" if mod else "额度预计已重置")
            if zh
            else (f"{mod} quota reset ready" if mod else "Quota reset ready")
        )
        dt = (
            (
                f"{who} 预计额度重置时间已到，正在自动尝试恢复…"
                if auto_en
                else f"{who} 预计额度重置时间已到。"
            )
            if zh
            else (
                f"{who} passed its quota reset window; auto-resuming…"
                if auto_en
                else f"{who} passed its quota reset window."
            )
        )
        tst = (
            (
                f"{mn} 预计额度重置时间已到，正在从断点恢复运行…"
                if auto_en
                else f"{mn} 预计额度重置时间已到，可恢复运行。"
            )
            if zh
            else (
                f"{mn} quota reset window reached; resuming…"
                if auto_en
                else f"{mn} quota reset window reached."
            )
        )
    else:
        t = "当前模型额度已用尽" if zh else "Model quota reached"
        ep = (f"（约 {eta} 后重置）" if zh else f" (resets in {eta})") if eta else ""
        sh = (
            (f"{mod} 额度已用尽{ep}" if mod else f"{t}{ep}")
            if zh
            else (f"{mod} quota reached{ep}" if mod else f"{t}{ep}")
        )
        dt = f"{who} 达到额度上限{ep}。" if zh else f"{who} hit its quota limit{ep}."
        tst = (
            f"{mn} 额度尚未重置{ep}，可换号或切换模型。"
            if zh
            else f"Out of quota: {mod or 'active model'}{ep}."
        )
    return mk(
        "quota",
        "paused_quota_ready" if due else "paused_quota",
        sh,
        t,
        dt,
        tst,
        model=mod or None,
        eta=None if due else eta,
        due=due,
        auto=ready,
        actor_ov=mem or actor,
    )


def _lookup_team_attr(app: Any, cands: set[str], ewg: str | None, attr: str) -> str:
    snap = getattr(app, "team_snapshot", None)
    if snap is None:
        return ""
    fb = ""
    for m in snap.members:
        if (m.agent in cands or any(p in cands for p in getattr(m, "prior_agents", ()))) and (
            v := getattr(m, attr, "")
        ):
            if not ewg or m.workgroup == ewg:
                return str(v)
            fb = fb or str(v)
    return fb


def _format_owner_model_badge(
    author: str,
    raw_model: str | None,
    *,
    max_cells: int = 28,
    raw_account: str = "",
    peer_labels: Sequence[str] = (),
) -> str:
    if max_cells <= 0:
        return ""
    mtag = compact_model_badge(raw_model, max_cells=min(16, max(6, max_cells)))
    achip = (
        format_compact_account_handle(
            raw_account, max_cells=min(15, max(8, max_cells // 2)), peer_labels=peer_labels
        )
        if raw_account
        else ""
    )
    aa = f"{author} {achip}".strip() if achip else author
    if aa and mtag:
        sb = _short_author(author) if author else ""
        sa = f"{sb} {achip}".strip() if achip else sb
        for left in (aa, sa):
            for sep in ("  ", " "):
                if cell_len(cand := f"{left}{sep}{mtag}") <= max_cells:
                    return cand
        if achip and author and max_cells >= 16:
            ta = format_compact_account_handle(
                raw_account,
                max_cells=max(8, min(11, max_cells - cell_len(sb) - cell_len(mtag) - 2)),
                peer_labels=peer_labels,
            )
            if ta and cell_len(cand := f"{sb} {ta} {mtag}") <= max_cells:
                return cand
        if max_cells >= 9:
            ref = sb if cell_len(sb) < cell_len(author) else author
            sm = compact_model_badge(
                raw_model,
                max_cells=min(cell_len(mtag), max(4, max_cells - 1 - min(cell_len(ref), 5))),
            )
            sa_b = compact_author_badge(author, max_cells=max(3, max_cells - 1 - cell_len(sm)))
            if sa_b and sm and cell_len(cand := f"{sa_b} {sm}") <= max_cells:
                return cand
        return (
            sb if cell_len(sb) <= max_cells else compact_author_badge(author, max_cells=max_cells)
        )
    if aa:
        return (
            aa if cell_len(aa) <= max_cells else compact_author_badge(author, max_cells=max_cells)
        )
    return compact_model_badge(raw_model, max_cells=max_cells) if mtag else ""


def _slice_cells(text: str, max_cells: int, from_end: bool) -> str:
    out, used = [], 0
    for ch in reversed(text) if from_end else text:
        w = cell_len(ch)
        if used + w > max_cells:
            break
        out.append(ch)
        used += w
    if from_end:
        out.reverse()
    return "".join(out)


def _trunc_cells(text: str, max_cells: int) -> str:
    if cell_len(text) <= max_cells:
        return text
    if max_cells <= 1:
        return "…" if max_cells == 1 else ""
    t = Text(text, no_wrap=True)
    t.truncate(max_cells, overflow="ellipsis")
    p = t.plain
    return (
        (f"{s}…" if (s := p[:-1].rstrip("-_./ ")) else "…")
        if p.endswith("…")
        else p.rstrip("-_./ ")
    )


def _short_stem(stem: str) -> str:
    low = stem.lower()
    return _AUTHOR_STEMS.get(low) or _AUTHOR_STEMS.get(low.rstrip("s"), stem)


def _short_author(author: str) -> str:
    if m := _IDX_SFX_RE.match(author):
        s = _short_stem(m.group(1))
        return f"{s}{m.group(2)}" if s != m.group(1) else author
    return _short_stem(author)


def _actor_zh(raw_member: str) -> str:
    _, ag = _store.split_member_reference(raw_member)
    if not ag:
        return ""
    rt = _store.infer_role_name(raw_member, {})
    rz = _store.localize_role_noun(rt, "zh")
    return f"{rz} {ag}" if (rz and rz != rt) else ag


def _extract_budget_figures(clean_raw: str) -> str:
    if not clean_raw:
        return ""
    match = _BUDGET_FIGURES_RE.search(clean_raw)
    return match.group(1).strip() if match else ""


def strip_raw_json_diagnostics(raw: str) -> str:
    return " ".join(_clean_multiline(raw).split()).strip(" :;,-")


def _clean_multiline(raw: str) -> str:
    if not raw or not raw.strip():
        return ""
    no_term = re.sub(r"\bterm_[0-9_a-zA-Z]+\b", "", raw.replace("\r\n", "\n").replace("\r", "\n"))
    lines: list[str] = []
    for ln in no_term.splitlines():
        st = re.sub(r"\{[^{}\n]*(?:\{[^{}\n]*\}[^{}\n]*)*\}", "", ln).rstrip()
        if st.strip():
            lines.append(st)
        elif lines and lines[-1] != "":
            lines.append("")
    return "\n".join(lines).strip()


def extract_pause_actor_member(raw_text: str) -> str | None:
    if not raw_text:
        return None
    for m in _ACTOR_RE.finditer(raw_text):
        wg, ag = m.group(1), m.group(2)
        if (
            wg == "global"
            or wg in _WORKGROUP_LABELS
            or _AUTO_WG_RE.match(wg)
            or (wg.endswith("s") and "-" in ag and ag.rsplit("-", 1)[-1].isdigit())
        ):
            return f"{wg}/{ag}"
    qm, _ = _qr.parse_quota_stop_actor_and_model(raw_text)
    return qm if (qm and "/" in qm) else None


ZH_TRANSLATIONS: dict[str, str] = {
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
    "control #{source}": "对照 #{source}",
    "Experiment cleanup unconfirmed": "待确认资源清理",
    "Verify jobs stopped before reusing resources: {nodes}": "复用设备前请核实作业已停止并释放资源：{nodes}",
    "Cost & usage": "成本与用量",
    "Message space": "消息空间",
    "Global messages": "全局消息",
    "Workgroup {name}": "同组可见：{name}",
    "Direct messages": "定向消息",
    "Team broadcast": "全局广播",
    "Group channel": "组内频道",
    "{count} msgs": "{count} 条消息",
    "latest {time}": "最新 {time}",
    "No messages in message space yet": "消息空间暂无内容",
    "Knowledge": "知识",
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
    "Pause after cost": "花满暂停",
    "rem": "余",
    "Unpriced": "未定价",
    "Total tokens": "总 Token",
    "Cache hit": "缓存命中率",
    "Active runtime": "活跃运行时长",
    "Experiment compute": "实验算力耗时",
    "{wall} ({units} unit-time)": "{wall}（设备单元时长 {units}）",
    "Unpriced models": "未定价模型",
    "{models} (set rates in ~/.config/forersi/pricing.toml)": "{models}（可在 ~/.config/forersi/pricing.toml 配置单价）",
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
    "{tokens} tok": "{tokens} Token",
    "Click for cost & usage details": "点击查看成本与用量明细",
    "Proposal": "节点方案",
    "Proposal summary": "方案说明",
    "Expected targets": "预期目标",
    "Experiments": "实验数据",
    "Watchdog report": "巡查报告",
    "Review report": "审查报告",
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
    "Reusable contributions": "可复用产出",
    "External references": "外部引用",
    "Knowledge references": "知识引用",
    "Fast probe (<15s)": "快速探针 (<15s)",
    "Exploration graph": "探索图",
    "Knowledge graph": "知识图谱",
    "Review verdicts": "审查裁决",
    "Oversight timeline": "巡检脉络",
    "Oversight steps": "巡检步骤",
    "Waiting for candidate reviews…": "等待候选节点进入审查…",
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
    "Verification & cards": "审查与成卡",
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
    "Node verification": "节点审查",
    "Frontier & seats": "席位与前沿脉搏",
    "Eval pipeline": "评测与租约流水",
    "Reflection cadence": "战略反思节律",
    "Empirical": "本场实证",
    "Distilled": "历史提纯",
    "Survey prior": "调研先验",
    "+{count} scripts": "+{count} 脚本",
    "Turn {turn} verified": "已核验（第 {turn} 轮）",
    "Verified T{turn}": "第 {turn} 轮已核验",
    "Checker verified": "审查已核验",
    "{count} linked": "关联 {count} 篇",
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
    "Queued for experiment": "排队中",
    "Queued for review": "待审查",
    "Awaiting conclusion": "已测待结项",
    "Awaiting closeout": "待结项确认",
    "Awaiting instruction": "待新指令",
    "Awaiting quota": "待配额",
    "Awaiting slot": "等待调度中",
    "{item} queued for experiment": "等 {item} 评测",
    "{item} queued for review": "等 {item} 审查",
    "{item} awaiting conclusion": "{item} 已测待结项",
    "{item} awaiting instruction": "{item} 待新指令",
    "{item} awaiting slot": "{item} 等待调度中",
    "Awaiting experiment queue": "等评测队列",
    "Awaiting review queue": "等审查",
    "Awaiting curation batch": "等知识整理",
    "Oversight standby": "巡检静默待命",
    "Pending explorers (×{count})": "待启动探索者（×{count}）",
    "Starts once baseline #0 is registered": "基线 #0 登记通过后启动",
    "Parsing task…": "解析任务需求…",
    "Handling escalation…": "处理巡查上报…",
    "Reviewing checkpoint…": "复核阶段状态…",
    "Verifying closeout…": "核验任务收口…",
    "Confirming resume plan…": "确认恢复方案…",
    "Preparing eval environment…": "准备评测环境…",
    "Auditing codebase & eval rules…": "摸底代码架构与评测基准…",
    "Studying framework…": "熟悉代码库与评估规范…",
    "Preparing #0 baseline…": "准备 #0 基线…",
    "Selecting direction…": "拟定新探索方向…",
    "Reflecting…": "反思复盘中…",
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
    "Awaiting {item} eval": "等 {item} 评测",
    "Awaiting {item} review": "等 {item} 审查",
    "Waiting on {item} experiment": "等 {item} 评测",
    "Waiting on {item} review": "等 {item} 审查",
    "Waiting on {item} closeout": "等 {item} 结项",
    "Monitoring {item}": "监控 {item} 实验",
    "Monitoring {item} inner run": "观察 {item} 内层运行",
    "Monitoring inner run": "观察内层运行",
    "Ready": "已就绪",
    "Queued": "排队中",
    "Sign in required": "需登录",
    "Sign in required ({harnesses})": "需登录（{harnesses}）",
    "Idle": "休眠中",
    "Retired": "已退役",
    "retired": "已退役",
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
    "Review conclusion": "审查结论与推进复盘",
    "Explorer notes": "探索补充说明",
    "Live workspace progress": "实时工作区进展",
    "No workspace file edits yet": "暂未修改工作区文件（阅读或调研中）",
    "{count} modified (+{ins} / -{dels})": "已改 {count} 个文件（+{ins} / -{dels}）",
    "{count} new files": "新增 {count} 个文件",
    "+{count} more files": "其余 {count} 个文件",
    "Conclusion": "方案结论",
    "Experiment request": "实验需求",
    "Commands": "执行命令",
    "Parent controls": "父节点实验对照",
    "Measurements": "测量指标",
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
    "Resource allocation failed. Ask the Coordinator to resubmit the task to retry.": "资源分配失败。请让协调者重新提交任务以重试。",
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
    "Reference": "参考",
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
    "Compute & local resources": "实验与本机资源",
    "Compute & remote resources": "实验与远端资源",
    "Local machine": "本机环境",
    "{cores} CPU cores": "{cores} 核 CPU",
    "{cores} CPU cores (load {load:.1f})": "{cores} 核 CPU（负载 {load:.1f}）",
    "{ram:.0f} GiB RAM": "{ram:.0f} GiB 内存",
    "load {load:.1f}": "负载 {load:.1f}",
    "Disk {free:.1f} / {total:.1f} GiB free ({used:.0f}% used)": "磁盘可用 {free:.1f} / {total:.1f} GiB（已用 {used:.0f}%）",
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
    "Refresh now [R]": "立即刷新 [R]",
    "Cancel [Esc]": "取消 [Esc]",
    "Refreshing {agent} conversation in place…": "正在原位刷新 {agent} 对话窗口…",
    "Details": "详情",
    "▶ Resume": "▶ 恢复运行",
    "○ Auto-resume": "○ 自动续跑",
    "Details [d]": "详情 [d]",
    "Pause & fault diagnostics": "异常与暂停诊断",
    "Collapse": "收起",
    "Copy details": "复制详情",
    "Copy [c]": "复制 [c]",
    "Close [Esc]": "关闭 [Esc]",
    "Open {member} →": "定位 {member} →",
    "Open inner session →": "进入子会话 →",
    "Inner session": "关联子会话",
    "Associated member": "关联成员",
    "Workflow log": "运行日志",
    "Recent workflow.log error excerpt": "workflow.log 尾部异常摘录",
    "New node": "新节点",
    "Selecting": "选方向中",
    "Selecting direction": "选方向中",
    "Reflecting": "反思复盘中",
    "Studying sources": "调研学习中",
    "Preparing baseline": "准备基线中",
    "Checking references": "评估历史引用中",
    "Scoping design": "摸底设计中",
    "Implementing": "代码实现中",
    "Settling turn": "结项收口中",
    "Diagnosing run": "诊断内层会话中",
    "Evolving workflow": "演进工作流中",
    "Supervising inner run": "督导内层演进中",
    "Authoring knowledge": "撰写知识卡中",
    "Current stage": "当前阶段",
    "Elapsed": "已运行",
    "Stage status": "阶段说明",
    "Seat focus": "席位分工",
    "Open {member} terminal →": "进入 {member} 终端 →",
    "Copied full diagnostic details": "已复制完整诊断信息",
}
