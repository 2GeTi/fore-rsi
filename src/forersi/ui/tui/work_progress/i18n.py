# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display status badges, colors, and English/Chinese UI translations for `Work progress`."""

from typing import Literal

from forersi.config import UiLanguage
from forersi.workflow_runtimes.exploration_pool import ExplorationItemStatus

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
    "Details →": "详情 →",
    "{count} nodes": "共 {count} 个",
    "Node": "节点",
    "Adopted {conditions}": "已采纳：{conditions}",
    "control #{source}": "对照 #{source}",
    "ref": "参考",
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
    "Lineage": "探索谱系",
    "Agent team": "Agent 团队",
    "Control & oversight": "全局与巡查",
    "Review pool": "审核池",
    "Experiment pool": "实验组",
    "Pending groups (×{count})": "待扩容工作组（×{count}）",
    "Starts once baseline #0 is registered": "基线 #0 登记通过后启动",
    "Parsing task…": "解析任务需求…",
    "Handling escalation…": "处理巡查上报…",
    "Confirming resume plan…": "确认恢复方案…",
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
    "Experimenter": "实验执行",
    "Conclusion": "方案结论",
    "Experiment request": "实验需求",
    "Commands": "执行命令",
    "Parent controls": "父节点实测对照",
    "Technical record": "工程记录",
    "Measurements": "测量指标",
    "Default config OOM (see child control)": "默认参数显存不足（由子分支补测基线）",
    "Baseline failed ({count})": "默认配置评测失败（{count}项）",
    "Evaluation failed ({count})": "评测失败（{count}项）",
    "Revising for retry": "修复重试实现中",
    "(ref)": "(参考)",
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
    "Reference only": "仅供参考",
    "Branch stop reason": "分支停止原因",
    "Exploration groups": "探索组",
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
    "Bootstrapping workflow…": "初始化工作流…",
    "Evolving workflow…": "演进工作流…",
    "Auditing workflow…": "审核工作流…",
    "Workflow": "工作流演进",
    "Workflow evolution": "工作流演进",
    "Workflow v{revision}": "工作流 v{revision}",
    "Workflow v{current}→v{target}": "工作流 v{current}→v{target}",
    "probe": "探测期",
    "Probing": "探测采样",
    "Observing": "轨迹观察",
    "Converged": "已收敛",
    "Bootstrapping…": "初始化中…",
    "Evolving…": "演进中…",
    "{count} patch": "{count} 个补丁",
    "{count} patches": "{count} 个补丁",
    "Click to inspect evolved workflow code, revisions, and base patches": (
        "点击查看演进工作流代码、版本记录与基础补丁"
    ),
    "Bootstrap": "初始引导",
    "Post-probe": "探测跃迁",
    "Co-evolve": "协同收敛",
    "{count} files": "{count} 个文件",
    "Standby · probing (v{revision}/{limit})": "待命 · 探测采样 (v{revision}/{limit})",
    "Standby · observing (v{revision}/{limit})": "待命 · 轨迹观察 (v{revision}/{limit})",
    "Converged (v{revision})": "已收敛 (v{revision})",
    "Inspect workflow →": "查看工作流演进 →",
    "Base workflow": "底座工作流",
    "Session artifact": "会话产物目录",
    "Reuse standalone": "独立复用命令",
    "Revisions ({count}/{limit})": "演进版本 ({count}/{limit})",
    "Bootstrapping initial workflow v1 alongside #0 warm-up…": (
        "正在与 #0 基线预热并发初始化 v1 工作流…"
    ),
    "Collecting Probe Wave 1 trajectories before evolving v1…": (
        "正在采集首波探测轨迹，完成后演进 v1 工作流…"
    ),
    "at {count} nodes": "节点数 {count}",
    "{count} nudges": "{count} 条在线提醒",
    "{count} directions": "{count} 个建议方向",
    "cap {cap}": "并发上限 {cap}",
    "Package files ({count})": "工作流包文件 ({count})",
    "Base patches ({count})": "底座补丁建议 ({count})",
    "Installed ForeRSI base files are verified untouched; any proposed base runtime improvements appear under meta_workflow/base_patches/.": (
        "已校验 ForeRSI 底座源码未被修改；涉及底座运行时的改进建议将写入 meta_workflow/base_patches/ 供人工审阅。"
    ),
    "Approved": "已批准",
    "Rejected": "已拒绝",
    "Exploring": "探索中",
    "Queued for experiment": "实验排队中",
    "Experimenting": "实验中",
    "Blocked": "受阻",
    "Not adopted": "未采纳",
    "Mature": "已成熟",
}
