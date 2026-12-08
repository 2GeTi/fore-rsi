# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display status badges, colors, model labels, and English/Chinese UI translations."""

import json
import re
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from forersi.agent_runtimes.usage_store import infer_role_name
from forersi.config import UiLanguage
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationItemStatus,
    ExplorationPool,
)

type DisplayStatus = ExplorationItemStatus | Literal["blocked"]

COLOR_BLUE = "#2f6fed"
COLOR_SKY = "#0891b2"
COLOR_GREEN = "#16a34a"
COLOR_AMBER = "#c27803"
COLOR_ROSE = "#e11d48"
COLOR_LAVENDER = "#7c3aed"

ACTIVE_STATUSES: frozenset[DisplayStatus] = frozenset(
    {
        "pending_confirmation",
        "approved",
        "exploring",
        "experimenting",
    }
)

STATUS_STYLES: dict[DisplayStatus, tuple[str, str]] = {
    "pending_confirmation": ("Pending confirmation", "default"),
    "approved": ("Approved", COLOR_GREEN),
    "rejected": ("Rejected", COLOR_ROSE),
    "exploring": ("Exploring", COLOR_BLUE),
    "queued_for_experiment": ("Queued for experiment", COLOR_AMBER),
    "experimenting": ("Experimenting", COLOR_SKY),
    "blocked": ("Blocked", COLOR_LAVENDER),
    "retired": ("Not adopted", "default"),
    "mature": ("Mature", COLOR_GREEN),
}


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


MODEL_EFFORT_PAREN_RE = re.compile(r"\s*\((?:low|medium|high|xhigh|max)\)\s*$", flags=re.IGNORECASE)
MODEL_EFFORT_SUFFIX_RE = re.compile(
    r"^(gemini-[0-9a-z.-]+?)-(?:low|medium|high|xhigh|max)$",
    flags=re.IGNORECASE,
)


def clean_model_label(raw_model: str | None) -> str:
    """Normalize display or transcript model strings into clean canonical model IDs."""
    if not raw_model:
        return ""
    cleaned = MODEL_EFFORT_PAREN_RE.sub("", raw_model.strip()).strip()
    lower = cleaned.lower()
    if lower in ("gemini 4 neon", "gemini-4-neon"):
        return "gemini-4-neon"
    if lower in ("gemini 4 hydrogen", "gemini-4-hydrogen"):
        return "gemini-4-hydrogen"
    if match := MODEL_EFFORT_SUFFIX_RE.match(cleaned):
        return match.group(1).lower()
    return cleaned


def compact_model_badge(raw_model: str | None, *, max_cells: int = 14) -> str:
    """Shorten a model ID (`gemini-4-neon` -> `neon`, `claude-opus-4-6` -> `opus-4.6`) for cards."""
    cleaned = clean_model_label(raw_model)
    if not cleaned:
        return ""
    lower = cleaned.lower()
    aliases = {
        "gemini-4-neon": "neon",
        "gemini-4-hydrogen": "hydrogen",
        "claude-opus-4-6": "opus-4.6",
        "claude-4.6-opus": "opus-4.6",
        "claude-sonnet-4-6": "sonnet-4.6",
        "claude-4.6-sonnet": "sonnet-4.6",
        "claude-haiku-4-5": "haiku-4.5",
        "gemini-3.1-pro-preview": "gemini-3.1-pro",
        "gemini-3-flash-preview": "gemini-3-flash",
    }
    short = aliases.get(lower, cleaned)
    if len(short) > max_cells:
        return short[: max(1, max_cells - 1)] + "…"
    return short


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
        return resolve_cached_reference_model(app, item.reused_from)

    agent_name = {
        "explorer": item.explorer_name,
        "checker": item.checker_name,
        "experimenter": item.experimenter_name,
    }[role]
    if not agent_name:
        return ""
    expected_wg = {
        "explorer": item.workgroup_name or "explorers",
        "checker": "checkers",
        "experimenter": "experimenters",
    }[role]

    team_snapshot = getattr(app, "team_snapshot", None)
    if team_snapshot is not None:
        fallback_model = ""
        for member in team_snapshot.members:
            if member.agent == agent_name and member.model:
                if not expected_wg or member.workgroup == expected_wg:
                    return clean_model_label(member.model)
                if not fallback_model:
                    fallback_model = clean_model_label(member.model)
        if fallback_model:
            return fallback_model

    usage_summary = getattr(app, "usage_summary", None)
    if usage_summary is not None:
        fallback_usage_model = ""
        for member in usage_summary.members:
            if member.agent != agent_name:
                continue
            candidate_model = ""
            if member.by_model:
                best = max(member.by_model.items(), key=lambda kv: kv[1].total_tokens)[0]
                candidate_model = clean_model_label(best)
            elif member.models:
                candidate_model = clean_model_label(member.models[0])
            if not candidate_model:
                continue
            if not expected_wg or member.workgroup == expected_wg:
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
    team_snapshot = getattr(app, "team_snapshot", None)
    if team_snapshot is not None:
        fallback_match = ""
        for member in team_snapshot.members:
            if member.agent == agent_name and member.role:
                if not workgroup_name or member.workgroup == workgroup_name:
                    return member.role
                if not fallback_match:
                    fallback_match = member.role
        if fallback_match:
            return fallback_match
    usage_summary = getattr(app, "usage_summary", None)
    if usage_summary is not None:
        for member in usage_summary.members:
            if member.agent == agent_name and member.role:
                return member.role
    return infer_role_name(agent_name, {}) or fallback_role


def resolve_cached_reference_model(app: Any, reused_from: str) -> str:
    """Look up a reused node's original creator model from sibling `<output_dir>/<ref_session>` once."""
    cache: dict[str, str] | None = getattr(app, "reference_model_cache", None)
    if cache is None:
        cache = {}
        with suppress(AttributeError):
            app.reference_model_cache = cache
    if reused_from in cache:
        return cache[reused_from]

    result = ""
    session_dir: Path | None = getattr(app, "session_directory", None)
    if session_dir is not None:
        output_root = session_dir.parent
        current_ref = reused_from
        visited: set[str] = set()
        for _ in range(4):
            if current_ref in visited:
                break
            visited.add(current_ref)
            ref_session, sep, ref_id = current_ref.rpartition(" #")
            if not sep or not ref_session.strip() or not ref_id.strip():
                break
            ref_dir = output_root / ref_session.strip()
            if not ref_dir.is_dir():
                break
            src_item: ExplorationItem | None = None
            with suppress(OSError, ValueError, FileNotFoundError):
                src_item = ExplorationPool(ref_dir, read_only=True).get(ref_id.strip())
            if src_item is None:
                break
            if src_item.explorer_model:
                result = clean_model_label(src_item.explorer_model)
                break
            if src_item.reused_from:
                current_ref = src_item.reused_from
                continue
            if src_item.explorer_name:
                result = read_saved_agent_model(
                    ref_dir, src_item.workgroup_name, src_item.explorer_name
                )
            break
    cache[reused_from] = result
    return result


def read_saved_agent_model(
    session_dir: Path,
    workgroup_name: str | None,
    agent_name: str,
) -> str:
    """Read `(workgroup_name, agent_name)`'s primary model from a saved session directory."""
    with suppress(OSError, ValueError):
        states = json.loads((session_dir / "runtime" / "agent_states.json").read_text("utf-8"))
        for entry in states.get("members", ()):
            if (
                isinstance(entry, dict)
                and entry.get("agent") == agent_name
                and (not workgroup_name or entry.get("workgroup") == workgroup_name)
                and (raw := str(entry.get("model") or "").strip())
            ):
                return clean_model_label(raw)
    with suppress(OSError, ValueError):
        usage = json.loads((session_dir / "runtime" / "usage.json").read_text("utf-8"))
        for entry in usage.get("members", ()):
            if isinstance(entry, dict) and entry.get("agent") == agent_name and (
                not workgroup_name or entry.get("workgroup") == workgroup_name
            ):
                by_model = entry.get("by_model")
                if isinstance(by_model, dict) and by_model:
                    best = max(
                        by_model.items(),
                        key=lambda kv: int(kv[1].get("total_tokens", 0))
                        if isinstance(kv[1], dict)
                        else 0,
                    )[0]
                    if best:
                        return clean_model_label(str(best))
                models = entry.get("models")
                if isinstance(models, list) and models and models[0]:
                    return clean_model_label(str(models[0]))
    return ""


ZH_TRANSLATIONS: dict[str, str] = {
    "No explorations to display": "暂无可显示的探索节点",
    "No team members to display": "暂无可显示的团队成员",
    "Zoom out (-)": "缩小进展图 (-)",
    "Reset zoom (0)": "重置进展图缩放 (0)",
    "Zoom in (+)": "放大进展图 (+)",
    "All explorations are hidden by the active status filter (click the filter dot above to show)": (
        "所有节点已被顶栏状态过滤隐藏（点击上方状态圆点可恢复显示）"
    ),
    "Waiting for task submission…": "等待提交任务…",
    "New explorations are paused.": "新探索已暂停。",
    "Exploration is paused.": "探索已暂停。",
    "Waiting for baseline #0 to be registered…": "等待登记基线 #0…",
    "Overview": "概览",
    "Goal": "优化目标",
    "Show full goal": "展开全文",
    "Collapse goal": "收起",
    "Explorations": "探索进展",
    "Benchmark comparison": "实测对比",
    "Expected target": "预期目标",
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
    "Message space ({count})": "消息空间（{count} 条）",
    "No messages in message space yet": "消息空间暂无内容",
    "Task knowledge": "任务知识库",
    "Domain knowledge ({count})": "知识（{count} 篇）",
    "Meta-knowledge ({count})": "元知识（{count} 篇）",
    "+{count} files": "+{count} 个文件",
    "Companion files ({count})": "配套文件（{count}）",
    "No knowledge entries yet": "暂无知识沉淀",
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
    "By role": "按角色拆分",
    "By model": "按模型拆分",
    "By node": "按节点拆分",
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
    "Total": "合计",
    "Est. cost": "估算成本",
    "Members": "成员明细",
    "Member": "成员",
    "Harness": "后端",
    "{tokens} tok": "{tokens} Token",
    "Click for cost & usage details": "点击查看成本与用量明细",
    "Proposal": "节点方案",
    "Experiments": "实验数据",
    "Watchdog report": "巡查报告",
    "Watchdog #{number}": "巡查报告 #{number}",
    "Review #{number}": "第 {number} 次巡查",
    "Cannot read file": "无法读取文件",
    "Loading report…": "正在读取报告…",
    "Parents": "父节点",
    "Outcome": "实验结论",
    "Experiment details": "实验记录",
    "Experiment running…": "评测运行中…",
    "Duration": "耗时",
    "estimated {duration}": "预计 {duration}",
    "actual {duration}": "实测 {duration}",
    "prior stages: {stages}": "前序阶段：{stages}",
    "prior stages: {count}": "已完成 {count} 个前序阶段",
    "Adopted conditions": "采纳工况",
    "Exploration graph": "探索图",
    "Agent team": "Agent 团队",
    "Control": "全局统筹",
    "Control & oversight": "全局与巡检",
    "Oversight pool": "巡检池",
    "Review pool": "审查池",
    "Experiment pool": "实验池",
    "Exploration pool": "探索池",
    "Workflow roles": "工作流角色",
    "To conclude": "待结项",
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
    "Cross-branch review…": "跨分支巡检与总结…",
    "Supervising {item}…": "实时监督与审校 {item}…",
    "Supervising inner run…": "实时穿透监督内层运行…",
    "Designing {item}…": "设计与重构 {item}…",
    "Designing workflow…": "设计与重构工作流…",
    "Running…": "运行中…",
    "sub {active}/{limit}": "子代理 {active}/{limit}",
    "sub {active}": "子代理 {active}",
    "Queued {item} for experiment": "{item} 排队待测",
    "Waiting on {item} experiment": "等待 {item} 实验结果",
    "Monitoring {item}": "监控 {item} 实验",
    "Ready": "就绪",
    "Queued": "排队中",
    "Idle": "休眠",
    "Finished": "已结束",
    "{count} reviews": "已发 {count} 份报告",
    "Team": "负责组",
    "Explorer": "探索",
    "Supervisor": "监督",
    "Designer": "设计",
    "Checker": "审查",
    "Experimenter": "实验",
    "Design & iteration log": "方案与推进记录",
    "Conclusion": "方案结论",
    "Experiment request": "实验需求",
    "Commands": "执行命令",
    "Parent controls": "父节点实测对照",
    "Measurements": "测量指标",
    "Default config OOM (see child control)": "默认参数显存不足（由子分支补测基线）",
    "Baseline failed ({count})": "默认配置评测失败（{count}项）",
    "Evaluation failed ({count})": "评测失败（{count}项）",
    "Revising for retry": "修复重试实现中",
    "Screen": "快筛",
    "Running · est. {duration}": "评测中 · 预计 {duration}",
    "Stage {stage} · implementing": "第 {stage} 阶段 · 实现中",
    "Awaiting direction review": "等待方向审核",
    "Implementing & exploring": "方案探索与实现中",
    "Waiting in experiment queue": "排队等待评测资源",
    "Running evaluation…": "评测运行中…",
    "Verified & adopted": "已验证定稿",
    "Unadopted branch": "未采纳",
    "Published": "已发布",
    "Metric": "指标",
    "Measured value": "实测值",
    "Baseline": "基线",
    "vs #{id}": "较 #{id}",
    "Control baseline": "对照基线",
    "Failed": "失败",
    "Screening / partial": "快筛/局部",
    "Branch stop reason": "分支停止原因",
    "{count} consecutive rounds without progress": "连续 {count} 轮无实质进展",
    "Paused": "已暂停",
    "New explorations paused": "新探索已暂停",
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
    "Pending confirmation": "待确认",
    "Reviewing reference adoption…": "审核历史引用迁移…",
    "Approved": "已批准",
    "Rejected": "已拒绝",
    "Exploring": "探索中",
    "Queued for experiment": "实验排队中",
    "Experimenting": "实验中",
    "Blocked": "受阻",
    "Not adopted": "未采纳",
    "Mature": "已成熟",
}
