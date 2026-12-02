# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display status badges, colors, and English/Chinese UI translations for `Work progress`."""

from typing import Literal

from fore_rsi.config import UiLanguage
from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItemStatus
from fore_rsi.workflow_runtimes.run_state import WorkflowState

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

WORKFLOW_STATUS_LABELS: dict[WorkflowState, str] = {
    WorkflowState.COMPLETED: "Workflow completed",
    WorkflowState.STOPPED: "Workflow stopped",
    WorkflowState.FAILED: "Workflow failed",
    WorkflowState.INTERRUPTED: "Workflow interrupted",
    WorkflowState.UNKNOWN: "Workflow state unknown",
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


ZH_TRANSLATIONS: dict[str, str] = {
    "No explorations to display": "暂无可显示的探索节点",
    "All explorations are hidden by the active status filter (click the filter dot above to show)": (
        "所有节点已被顶栏状态过滤隐藏（点击上方状态圆点可恢复显示）"
    ),
    "Coordinator is parsing the task and starting the team…": "协调者正在解析任务并启动团队…",
    "Seed team is studying the codebase and environment to register baseline #0…": (
        "种子团队正在调研代码与实验环境并准备根基线 #0…"
    ),
    "Overview": "概览",
    "Goal": "优化目标",
    "Show full goal": "展开全文",
    "Collapse goal": "收起",
    "Explorations": "探索进展",
    "Benchmark comparison": "实测对比",
    "Show {count} more measured branches": "显示其余 {count} 个未达标分支",
    "Hide extra measured branches": "收起未达标分支",
    "Show {count} retired / unadopted branches": "展开 {count} 个未采纳/已拒绝分支",
    "Hide retired / unadopted branches": "收起未采纳/已拒绝分支",
    "Details →": "详情 →",
    "{count} nodes": "共 {count} 个",
    "Node": "节点",
    "Branch": "方案",
    "Status": "状态",
    "Summary": "进展摘要",
    "Adopted {conditions}": "已采纳：{conditions}",
    "control #{source}": "对照 #{source}",
    "ref": "参考",
    "Experiment cleanup unconfirmed": "待确认资源清理",
    "Verify jobs stopped before reusing resources: {nodes}": (
        "复用设备前请核实作业已停止并释放资源：{nodes}"
    ),
    "Workflow paused before exploration finished. Run `fore-rsi resume` to continue.": (
        "工作流已暂停，点击左下角「恢复运行」或执行 fore-rsi resume 可继续。"
    ),
    "Cost & usage": "成本与用量",
    "Shared & profiles": "共享与剖析",
    "Architecture & runbooks ({count})": "架构画像与实验手册（{count} 份）",
    "Steady-state & performance profiles ({count})": "稳态与性能剖析（{count} 份）",
    "Shared benchmarks & notes ({count})": "共享微基准与脚本（{count} 份）",
    "No shared profiles or runbooks yet": "暂无共享剖析文档或运行手册",
    "Task knowledge": "任务知识库",
    "Domain knowledge ({count})": "知识（{count} 篇）",
    "Meta-knowledge ({count})": "元知识（{count} 篇）",
    "Session": "本会话沉淀",
    "Built-in": "内置基线",
    "No knowledge entries yet": "暂无知识沉淀",
    "No overview report yet": "暂无概览报告",
    "No token or experiment usage recorded yet": "暂无模型 Token 或实验算力记录",
    "Estimated cost": "估算成本",
    "Unpriced": "未定价",
    "Total tokens": "总 Token",
    "Cache hit": "缓存命中率",
    "cache": "缓存",
    "Active runtime": "活跃运行时长",
    "Experiment compute": "实验算力耗时",
    "{wall} ({units} unit-time)": "{wall}（设备单元时长 {units}）",
    "{turns} calls · {uncached} uncached · {cached} cached · {output} out": (
        "{turns} 次调用 · 未缓存 {uncached} · 缓存 {cached} · 输出 {output}"
    ),
    "{turns} calls · {uncached} uncached · {cached} cached · {write} write · {output} out": (
        "{turns} 次调用 · 未缓存 {uncached} · 缓存读 {cached} · 缓存写 {write} · 输出 {output}"
    ),
    "Unpriced models": "未定价模型",
    "{models} (set rates in ~/.config/fore-rsi/pricing.toml)": (
        "{models}（可在 ~/.config/fore-rsi/pricing.toml 配置单价）"
    ),
    "By role": "按角色拆分",
    "By model": "按模型拆分",
    "($/1M: in/cache/out, ↑ tiered)": "（单价 $/1M：输入/缓存/输出，↑ 含长上下文阶梯）",
    "Role": "角色",
    "Model": "模型",
    "Rate ($/1M)": "单价 ($/1M)",
    "Share": "占比",
    "Calls": "调用",
    "Input (cached)": "输入（缓存率）",
    "{turns} calls": "{turns} 次调用",
    "Uncached in": "未缓存输入",
    "Cache read": "缓存读取",
    "Cache write": "缓存写入",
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
    "Duration": "实验耗时",
    "estimated {duration}": "预计 {duration}",
    "actual {duration}": "实测 {duration}",
    "prior stages: {stages}": "前序阶段：{stages}",
    "prior stages: {count}": "已完成 {count} 轮阶段实验",
    "Adopted conditions": "采纳工况",
    "Lineage": "探索谱系",
    "Agent team": "Agent 团队",
    "Control & oversight": "全局与巡查",
    "Experiment pool": "实验组",
    "Pending groups (×{count})": "待扩容工作组（×{count}）",
    "Forks once current direction settles": "等前序选题落定后自动 fork",
    "Parsing task…": "解析任务需求…",
    "Handling team messages…": "处理团队消息…",
    "Preparing cluster & runbook…": "准备集群环境与实验手册…",
    "Auditing codebase & eval rules…": "摸底代码架构与评测基准…",
    "Studying framework…": "熟悉代码库与评估规范…",
    "Preparing #0 baseline…": "准备 #0 基线…",
    "Selecting direction…": "拟定新探索方向…",
    "Reviewing direction…": "审核探索方向…",
    "Implementing {item}…": "代码实现 {item}…",
    "Implementing…": "代码实现中…",
    "Reviewing {item} code & spec…": "审核 {item} 实现与实验方案…",
    "Reviewing code & spec…": "审核实现与实验方案…",
    "Running {item}…": "运行 {item} 实验…",
    "Running experiment…": "实验运行中…",
    "Checking running experiments…": "巡检后台实验中…",
    "Concluding {item}…": "分析 {item} 实验结果…",
    "Analyzing results…": "分析实验结果…",
    "Auditing {item} conclusion…": "复核 {item} 结论…",
    "Auditing conclusion…": "复核阶段结论…",
    "Reviewing {item} finish…": "审核 {item} 结项…",
    "Reviewing finish…": "审核分支结项…",
    "Cross-branch review…": "跨分支巡查与总结…",
    "Running…": "运行中…",
    "Queued {item} for experiment": "{item} 排队待测",
    "Waiting on {item} experiment": "等待 {item} 实验结果",
    "Monitoring {item}": "监控 {item} 实验",
    "Ready": "就绪",
    "Queued": "排队中",
    "Idle": "休眠",
    "Finished": "已结束",
    "{count} reviews": "已发 {count} 份报告",
    "{count} reviews published": "已发布 {count} 份巡查报告",
    "Active on #{item}": "当前负责 #{item}",
    "Team": "负责组",
    "Experimenter": "实验执行",
    "Conclusion": "方案结论",
    "Experiment request": "实验需求",
    "Commands": "执行命令",
    "Parent controls": "父节点实测对照",
    "Technical record": "工程记录",
    "Measurements": "测量指标",
    "Root baseline": "根基线待测",
    "Default config OOM (see child control)": "默认参数显存不足（由子分支补测基线）",
    "Baseline failed ({count})": "默认配置评测失败（{count}项）",
    "Evaluation failed ({count})": "评测失败（{count}项）",
    "Revising for retry": "修复重试实现中",
    "(ref)": "(参考)",
    "Evaluation failed": "评测失败",
    "Running · est. {duration}": "评测中 · 预计 {duration}",
    "Stage {stage} · implementing": "已完成 {stage} 轮筛查 · 实现中",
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
    "reported by #{source}": "由 #{source} 报告",
    "Failed": "失败",
    "Reference only": "仅供参考",
    "Code workspace": "代码目录",
    "Stopped": "已停止",
    "Task stopped": "任务已停止",
    "Time budget exhausted": "时间预算已用完",
    "Stop condition met": "已满足停止条件",
    "Stopped by user": "已按用户要求停止",
    "Workflow completed": "工作流已完成",
    "Workflow stopped": "工作流已停止",
    "Workflow failed": "工作流失败",
    "Workflow interrupted": "工作流已中断",
    "Workflow state unknown": "工作流状态未知",
    "Branch stop reason": "分支停止原因",
    "Exploration groups": "探索组",
    "Paused": "已暂停",
    "Experiment team blocked": "实验团队受阻",
    "Resource allocation failed. Ask the Coordinator to resubmit the task to retry.": (
        "资源分配失败。请让协调者重新提交任务以重试。"
    ),
    "Experiment cleanup is unconfirmed.": "实验资源清理尚未确认。",
    "Verify cleanup and notify the Coordinator.": "请核实清理后通知协调者。",
    "Check that jobs stopped and resources were released.": "请核实作业是否结束、资源是否释放。",
    "No experiment result yet": "暂无实验数据",
    "External reference": "外部引用",
    "Collapse details": "收起详情",
    "Expand details": "展开详情",
    "Resume": "恢复运行",
    "▶ Resume": "▶ 恢复运行",
    "↻ Resuming…": "↻ 恢复中…",
    "⏸ Pause": "⏸ 暂停",
    "↻ Pausing…": "↻ 暂停中…",
    "■ Terminate": "■ 终止",
    "■ Confirm": "■ 确认终止",
    "↻ Terminating…": "↻ 终止中…",
    "Resume workflow execution": "恢复工作流运行",
    "Resuming workflow…": "正在恢复工作流…",
    "Pausing workflow…": "正在暂停工作流…",
    "Terminating task…": "正在终止任务…",
    "Click Confirm again within 4s to terminate task": "请在 4 秒内再次点击「确认终止」以结束任务",
    "Click Resume or message Coordinator to resume": "点击恢复运行或给协调者发消息以恢复运行",
    "Pending confirmation": "待确认",
    "Approved": "已批准",
    "Rejected": "已拒绝",
    "Exploring": "探索中",
    "Queued for experiment": "实验排队中",
    "Experimenting": "实验中",
    "Blocked": "受阻",
    "Not adopted": "未采纳",
    "Mature": "已成熟",
}
